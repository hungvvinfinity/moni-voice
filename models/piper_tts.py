"""
Simple Piper TTS provider.

Each voice model is loaded ONCE (1 ONNX session per voice) and shared across
all worker threads.  ``replicas`` controls only the number of concurrent
worker threads in the ThreadPoolExecutor — NOT the number of model copies.
This keeps VRAM usage low: loading 20 voices with replicas=4 still creates
only 20 ONNX sessions, not 80.

Environment variables:
    PIPER_VOICE: Default voice model name (default: en_US-lessac-medium)
    PIPER_MODELS_DIR: Directory for voice models (default: ./piper_voices)
    PIPER_REPLICAS: Concurrent worker count (fallback to TTS_MODEL_REPLICAS)
    PIPER_EXECUTOR_WORKERS: Executor pool size (fallback to TTS_MODEL_EXECUTOR_WORKERS)
    TTS_USE_CUDA: Shared CUDA switch for all engines (1/0/auto)
    TTS_MODEL_REPLICAS: Shared concurrent worker count for all engines
    TTS_MODEL_EXECUTOR_WORKERS: Shared executor workers for all engines
"""

from __future__ import annotations

import asyncio
import gc
import io
import json
import logging
import os
import wave
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from time import perf_counter
from typing import Optional

from piper import PiperVoice


class PiperTTSModel:
    """Minimal text-to-speech model powered by Piper."""

    def __init__(self) -> None:
        self._logger = logging.getLogger(__name__)
        self.models_dir = Path(os.getenv("PIPER_MODELS_DIR", "./piper_voices"))
        self.default_voice = os.getenv("PIPER_VOICE", "en_US-lessac-medium")
        self.use_cuda = self._resolve_use_cuda()
        raw_replicas = int(
            os.getenv(
                "PIPER_REPLICAS",
                os.getenv("TTS_MODEL_REPLICAS", "1"),
            )
        )
        self.replicas = max(1, raw_replicas)
        self.executor_workers = max(
            self.replicas,
            int(
                os.getenv(
                    "PIPER_EXECUTOR_WORKERS",
                    os.getenv("TTS_MODEL_EXECUTOR_WORKERS", str(self.replicas)),
                )
            ),
        )
        self.voice_map_path = Path(__file__).resolve().parent.parent / "piper_voice_map.json"
        self.voice_map = self._load_voice_map()

        self.voice_name: Optional[str] = None
        self.voice: Optional[PiperVoice] = None
        self.sample_rate = 22050
        self._load_lock = asyncio.Lock()
        # Voice cache: {voice_name: {"voice": PiperVoice, "sample_rate": int}}
        self._voice_cache: dict[str, dict] = {}
        self._executor = ThreadPoolExecutor(
            max_workers=self.executor_workers,
            thread_name_prefix="piper-tts",
        )

    def _resolve_use_cuda(self) -> bool:
        raw = os.getenv("TTS_USE_CUDA", "auto").strip().lower()
        if raw in {"1", "true", "yes", "on"}:
            return True
        if raw in {"0", "false", "no", "off"}:
            return False

        try:
            import onnxruntime as ort

            return "CUDAExecutionProvider" in ort.get_available_providers()
        except Exception:
            return False

    async def initialize(self) -> None:
        await self._ensure_voice_loaded(self.default_voice)

    def _load_voice_map(self) -> dict[str, str]:
        if not self.voice_map_path.exists():
            self._logger.warning("Voice map not found at %s", self.voice_map_path)
            return {}

        try:
            data = json.loads(self.voice_map_path.read_text(encoding="utf-8"))
            if not isinstance(data, dict):
                return {}
            return {str(k).lower(): str(v) for k, v in data.items()}
        except Exception as e:
            self._logger.warning("Failed to load voice map %s: %s", self.voice_map_path, e)
            return {}

    def _resolve_voice(self, language: str, voice: Optional[str]) -> str:
        if voice:
            return voice

        lang_code = str(language or "").strip().lower().split("-", 1)[0].split("_", 1)[0]
        if lang_code and lang_code in self.voice_map:
            return self.voice_map[lang_code]
        return self.default_voice

    async def _ensure_voice_loaded(self, voice_name: str) -> None:
        # Fast path: already cached, no lock needed
        if voice_name in self._voice_cache:
            entry = self._voice_cache[voice_name]
            self.voice = entry["voice"]
            self.voice_name = voice_name
            self.sample_rate = entry["sample_rate"]
            return

        async with self._load_lock:
            # Double-check after acquiring lock
            if voice_name in self._voice_cache:
                entry = self._voice_cache[voice_name]
                self.voice = entry["voice"]
                self.voice_name = voice_name
                self.sample_rate = entry["sample_rate"]
                return

            self.models_dir.mkdir(parents=True, exist_ok=True)
            model_file = self.models_dir / f"{voice_name}.onnx"
            config_file = self.models_dir / f"{voice_name}.onnx.json"

            if not model_file.exists() or not config_file.exists():
                await self._download_voice(voice_name, self.models_dir)

            self._logger.info(
                "Loading Piper voice: %s (1 session, %d concurrent workers)",
                voice_name, self.replicas,
            )
            voice_instance = PiperVoice.load(
                str(model_file),
                str(config_file),
                use_cuda=self.use_cuda,
            )

            self._voice_cache[voice_name] = {
                "voice": voice_instance,
                "sample_rate": voice_instance.config.sample_rate,
            }
            self._logger.info(
                "Cached Piper voice: %s (workers=%d, total cached voices: %d)",
                voice_name, self.replicas, len(self._voice_cache),
            )

            self.voice = voice_instance
            self.voice_name = voice_name
            self.sample_rate = voice_instance.config.sample_rate

    async def _download_voice(self, voice_name: str, models_dir: Path) -> None:
        try:
            from piper.download_voices import download_voice

            loop = asyncio.get_running_loop()
            await loop.run_in_executor(
                None,
                lambda: download_voice(voice_name, models_dir, force_redownload=False),
            )
        except Exception as e:
            raise RuntimeError(f"Failed to download voice '{voice_name}': {e}") from e

    async def synthesize(
        self,
        text: str,
        language: str = "en",
        voice: Optional[str] = None,
        prompt_audio: Optional[str] = None,
        prompt_text: Optional[str] = None,
        trace_id: Optional[str] = None,
    ) -> bytes:
        _ = prompt_audio
        _ = prompt_text
        t_total_start = perf_counter()
        req = trace_id or "unknown"

        if not isinstance(text, str) or not text.strip():
            raise ValueError("Text input is empty")

        selected_voice = self._resolve_voice(language=language, voice=voice)
        t_wait_voice_start = perf_counter()
        await self._ensure_voice_loaded(selected_voice)
        t_wait_voice = perf_counter() - t_wait_voice_start

        cache_entry = self._voice_cache.get(selected_voice)
        if not cache_entry:
            raise RuntimeError("Piper voice is not initialized")
        voice_instance = cache_entry["voice"]

        loop = asyncio.get_running_loop()
        perf: dict[str, float] = {}

        def generate() -> bytes:
            t_exec_start = perf_counter()
            t_synth_start = perf_counter()
            wav_buffer = io.BytesIO()
            with wave.open(wav_buffer, "wb") as wav_file:
                voice_instance.synthesize_wav(text.strip(), wav_file)
            perf["synthesize_s"] = perf_counter() - t_synth_start
            t_wav_start = perf_counter()
            wav_value = wav_buffer.getvalue()
            perf["wav_extract_s"] = perf_counter() - t_wav_start
            perf["executor_compute_s"] = perf_counter() - t_exec_start
            return wav_value

        t_executor_start = perf_counter()
        wav_bytes = await loop.run_in_executor(self._executor, generate)
        t_executor = perf_counter() - t_executor_start
        t_total = perf_counter() - t_total_start
        self._logger.info(
            (
                "[perf][piper][%s] chars=%d voice=%s "
                "wait_voice=%.3fs executor=%.3fs "
                "synthesize=%.3fs wav=%.3fs total=%.3fs"
            ),
            req,
            len(text),
            selected_voice,
            t_wait_voice,
            t_executor,
            perf.get("synthesize_s", 0.0),
            perf.get("wav_extract_s", 0.0),
            t_total,
        )
        return wav_bytes

    async def cleanup(self) -> None:
        self._executor.shutdown(wait=False, cancel_futures=True)
        self._voice_cache.clear()
        self.voice = None
        self.voice_name = None

    async def release_voice_cache(self, keep_voice: Optional[str] = None) -> int:
        """Release cached Piper voices and return number of evicted entries."""
        evicted = 0
        async with self._load_lock:
            keys = list(self._voice_cache.keys())
            keep = keep_voice.strip() if keep_voice else None
            for voice_name in keys:
                if keep and voice_name == keep:
                    continue
                entry = self._voice_cache.pop(voice_name, None)
                if entry is not None:
                    evicted += 1

            if keep and keep in self._voice_cache:
                entry = self._voice_cache[keep]
                self.voice = entry["voice"]
                self.voice_name = keep
                self.sample_rate = entry["sample_rate"]
            elif not self._voice_cache:
                self.voice = None
                self.voice_name = None

        if evicted > 0:
            gc.collect()
        return evicted
