"""
Kokoro TTS Provider.

Environment variables:
    KOKORO_DEFAULT_LANGUAGE: language code (default: ja)
    KOKORO_DEFAULT_VOICE: voice id (default: af_heart)
    KOKORO_DEFAULT_SPEED: speech speed factor (default: 1.0)
    KOKORO_REPO_ID: optional HuggingFace repo id
    KOKORO_DEVICE: optional torch device
"""

from __future__ import annotations

import asyncio
import gc
import io
import logging
import os
import wave
from typing import Optional


class KokoroTTSModel:
    """Text-to-Speech model powered by Kokoro."""

    _LANGUAGE_MAP = {
        "ja": "j",
        "jp": "j",
        "j": "j",
        # Current Kokoro release does not expose Korean, map to Japanese fallback.
        "ko": "j",
        "kr": "j",
        "k": "j",
    }

    def __init__(self) -> None:
        self._logger = logging.getLogger(__name__)
        self.default_language = os.getenv("KOKORO_DEFAULT_LANGUAGE", "ja").strip().lower()
        self.default_voice = os.getenv("KOKORO_DEFAULT_VOICE", "af_heart").strip()
        self.default_speed = float(os.getenv("KOKORO_DEFAULT_SPEED", "1.0"))
        self.repo_id = os.getenv("KOKORO_REPO_ID", "").strip() or None
        self.device = os.getenv("KOKORO_DEVICE", "").strip() or None

        self.voice_name: Optional[str] = None
        self.sample_rate = 24000
        self._pipelines: dict[str, object] = {}
        self._load_lock = asyncio.Lock()

    def _resolve_language(self, language: str) -> str:
        normalized = (language or "").strip().lower()
        if not normalized:
            normalized = self.default_language

        if normalized in {"ko", "kr", "k"}:
            self._logger.warning(
                "Kokoro does not natively support Korean in this version; "
                "falling back to Japanese pipeline."
            )
        return self._LANGUAGE_MAP.get(normalized, "j")

    async def initialize(self) -> None:
        """Initialize and preload default Kokoro pipeline."""
        await self._ensure_pipeline_loaded(self._resolve_language(self.default_language))

    async def warmup_language(self, language: str) -> None:
        """Preload a specific language pipeline."""
        await self._ensure_pipeline_loaded(self._resolve_language(language))

    async def _ensure_pipeline_loaded(self, language_code: str) -> None:
        async with self._load_lock:
            if language_code in self._pipelines:
                return

            try:
                from kokoro import KPipeline
            except ImportError as e:
                raise RuntimeError(
                    "Kokoro dependencies missing. Install with: pip install kokoro"
                ) from e

            loop = asyncio.get_running_loop()
            self._logger.info("Loading Kokoro pipeline for language: %s", language_code)

            def load_pipeline():
                kwargs = {"lang_code": language_code, "repo_id": self.repo_id}
                if self.device:
                    kwargs["device"] = self.device
                return KPipeline(**kwargs)

            self._pipelines[language_code] = await loop.run_in_executor(None, load_pipeline)
            self._logger.info("Kokoro pipeline ready: %s", language_code)

    async def synthesize(
        self,
        text: str,
        language: str = "ja",
        voice: Optional[str] = None,
        prompt_audio: Optional[str] = None,
        prompt_text: Optional[str] = None,
    ) -> bytes:
        """Synthesize speech from text and return WAV bytes."""
        _ = prompt_audio
        _ = prompt_text
        if not text or not text.strip():
            raise ValueError("Text input is empty")

        try:
            import numpy as np
        except ImportError as e:
            raise RuntimeError("Kokoro dependencies missing. Install with: pip install numpy") from e

        lang_code = self._resolve_language(language)
        await self._ensure_pipeline_loaded(lang_code)

        pipeline = self._pipelines[lang_code]
        selected_voice = (voice or self.default_voice).strip() or "af_heart"
        self.voice_name = selected_voice
        loop = asyncio.get_running_loop()

        def generate() -> bytes:
            chunks = []
            for _gs, _ps, audio in pipeline(
                text,
                voice=selected_voice,
                speed=self.default_speed,
                split_pattern=r"\n+",
            ):
                if audio is not None:
                    chunks.append(audio)

            if not chunks:
                raise RuntimeError("Kokoro returned empty audio output")

            audio = np.concatenate(chunks, axis=0).astype(np.float32)
            audio = np.clip(audio, -1.0, 1.0)
            pcm16 = (audio * 32767.0).astype(np.int16)

            wav_buffer = io.BytesIO()
            with wave.open(wav_buffer, "wb") as wav_file:
                wav_file.setnchannels(1)
                wav_file.setsampwidth(2)
                wav_file.setframerate(self.sample_rate)
                wav_file.writeframes(pcm16.tobytes())
            return wav_buffer.getvalue()

        return await loop.run_in_executor(None, generate)

    async def cleanup(self) -> None:
        """Cleanup resources."""
        self._pipelines.clear()
        self.voice_name = None

    async def release_runtime_cache(self) -> int:
        """Release loaded Kokoro pipelines and return number of evicted pipelines."""
        async with self._load_lock:
            released = len(self._pipelines)
            self._pipelines.clear()
        gc.collect()
        try:
            import torch

            if torch.cuda.is_available():
                torch.cuda.empty_cache()
        except Exception:
            pass
        return released
