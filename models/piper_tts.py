"""
Piper TTS Provider.

Environment variables:
    PIPER_VOICE: Voice model name (default: en_US-lessac-medium)
    PIPER_MODELS_DIR: Directory for voice models (default: ./piper_voices)
    PIPER_LENGTH_SCALE: Synthesis length scale (default: 1.0)
    PIPER_HEAD_SILENCE_SECONDS: Leading silence duration (default: 0.30)
    PIPER_TAIL_SILENCE_SECONDS: Trailing silence duration (default: 0.30)
    PIPER_MAX_RETRY_ATTEMPTS: Max synth attempts for transient ONNX errors (default: 3)
    PIPER_ORT_LOG_SEVERITY_LEVEL: ONNXRuntime log severity (default: 4=fatal)
"""

import asyncio
import io
import json
import logging
import os
import re
import shutil
import subprocess
import wave
from pathlib import Path
from typing import Optional


class PiperTTSModel:
    """Text-to-Speech model powered by Piper."""

    _SPOKEN_PUNCTUATION_LANGS = {"vi"}

    def __init__(self) -> None:
        self._logger = logging.getLogger(__name__)
        os.environ.setdefault(
            "ORT_LOG_SEVERITY_LEVEL",
            os.getenv("PIPER_ORT_LOG_SEVERITY_LEVEL", "4"),
        )
        self.models_dir = Path(os.getenv("PIPER_MODELS_DIR", "./piper_voices"))
        self.default_voice = os.getenv("PIPER_VOICE", "en_US-lessac-medium")
        self.length_scale = float(os.getenv("PIPER_LENGTH_SCALE", "1.2"))
        self.max_retry_attempts = max(1, int(os.getenv("PIPER_MAX_RETRY_ATTEMPTS", "3")))
        self.head_silence_seconds = max(
            0.0, float(os.getenv("PIPER_HEAD_SILENCE_SECONDS", "0.30"))
        )
        self.tail_silence_seconds = max(
            0.0, float(os.getenv("PIPER_TAIL_SILENCE_SECONDS", "0.30"))
        )
        self.voice_map_path = Path(__file__).resolve().parent.parent / "piper_voice_map.json"
        self.voice_map = self._load_voice_map()
        self.voice_name: Optional[str] = None
        self.voice = None
        self.sample_rate = 22050
        self._load_lock = asyncio.Lock()
        self._synthesize_lock = asyncio.Lock()

    async def initialize(self) -> None:
        """Initialize and preload default Piper voice."""
        await self._ensure_voice_loaded(self.default_voice)

    def _load_voice_map(self) -> dict[str, str]:
        """Load language-to-voice mapping from JSON file."""
        if not self.voice_map_path.exists():
            self._logger.warning(
                "Voice map not found at %s; fallback to default voice",
                self.voice_map_path,
            )
            return {}

        try:
            with self.voice_map_path.open("r", encoding="utf-8") as f:
                data = json.load(f)
            if not isinstance(data, dict):
                self._logger.warning(
                    "Invalid voice map format in %s; expected object",
                    self.voice_map_path,
                )
                return {}
            return {str(k).lower(): str(v) for k, v in data.items()}
        except Exception as e:
            self._logger.warning("Failed to load voice map %s: %s", self.voice_map_path, e)
            return {}

    def _resolve_voice(self, language: str, voice: Optional[str]) -> str:
        """Resolve voice by explicit voice or language map with fallback."""
        if voice:
            return voice

        normalized = (language or "").strip().lower()
        if not normalized:
            return self.default_voice

        lang_code = normalized.split("-", 1)[0].split("_", 1)[0]
        mapped_voice = self.voice_map.get(lang_code)
        if mapped_voice:
            return mapped_voice

        self._logger.info(
            "No mapped voice for language '%s'; using default voice '%s'",
            language,
            self.default_voice,
        )
        return self.default_voice

    @staticmethod
    def _is_unsupported_phoneme_error(error: Exception) -> bool:
        """Detect voice config using phoneme type unsupported by current piper."""
        return isinstance(error, ValueError) and "not a valid PhonemeType" in str(error)

    @staticmethod
    def _is_recoverable_onnx_error(error: Exception) -> bool:
        """Detect transient ONNXRuntime inference failures worth retrying."""
        error_text = str(error)
        return "ONNXRuntimeError" in error_text or "ScatterND" in error_text

    def _normalize_text(self, text: str, language: str = "") -> str:
        """Normalize text formatting without forcing punctuation."""
        lang_code = (language or "").strip().lower().split("-", 1)[0].split("_", 1)[0]
        text = text.strip()
        text = re.sub(r"\.{2,}", ".", text)
        text = re.sub(r"\s+", " ", text)
        text = re.sub(r"[.!?]{2,}$", ".", text)
        if lang_code in self._SPOKEN_PUNCTUATION_LANGS:
            text = re.sub(r"[.!?。！？…,:;]+", " ", text)
            text = re.sub(r"\s+", " ", text).strip()
        return text

    @staticmethod
    def _pad_silence_pcm(
        wav_bytes: bytes, head_silence_seconds: float, tail_silence_seconds: float
    ) -> bytes:
        """Add leading/trailing silence directly on PCM data as fallback."""
        if head_silence_seconds <= 0 and tail_silence_seconds <= 0:
            return wav_bytes

        with wave.open(io.BytesIO(wav_bytes), "rb") as src_wav:
            channels = src_wav.getnchannels()
            sample_width = src_wav.getsampwidth()
            sample_rate = src_wav.getframerate()
            pcm_data = src_wav.readframes(src_wav.getnframes())

        head_frames = max(0, int(sample_rate * head_silence_seconds))
        tail_frames = max(0, int(sample_rate * tail_silence_seconds))
        head_bytes = b"\x00" * (head_frames * channels * sample_width)
        tail_bytes = b"\x00" * (tail_frames * channels * sample_width)

        out_buffer = io.BytesIO()
        with wave.open(out_buffer, "wb") as dst_wav:
            dst_wav.setnchannels(channels)
            dst_wav.setsampwidth(sample_width)
            dst_wav.setframerate(sample_rate)
            dst_wav.writeframes(head_bytes + pcm_data + tail_bytes)
        return out_buffer.getvalue()

    def _pad_silence_ffmpeg(
        self, wav_bytes: bytes, head_silence_seconds: float, tail_silence_seconds: float
    ) -> bytes:
        """Add leading/trailing silence via ffmpeg filters."""
        if head_silence_seconds <= 0 and tail_silence_seconds <= 0:
            return wav_bytes

        ffmpeg_bin = shutil.which("ffmpeg")
        if not ffmpeg_bin:
            raise RuntimeError("ffmpeg not found in PATH")

        filters: list[str] = []
        if head_silence_seconds > 0:
            delay_ms = max(1, int(round(head_silence_seconds * 1000)))
            filters.append(f"adelay={delay_ms}:all=1")
        if tail_silence_seconds > 0:
            filters.append(f"apad=pad_dur={tail_silence_seconds:.3f}")

        command = [
            ffmpeg_bin,
            "-hide_banner",
            "-loglevel",
            "error",
            "-nostdin",
            "-f",
            "wav",
            "-i",
            "pipe:0",
            "-af",
            ",".join(filters),
            "-f",
            "wav",
            "pipe:1",
        ]
        process = subprocess.run(
            command,
            input=wav_bytes,
            stdout=subprocess.PIPE,
            stderr=subprocess.PIPE,
            check=False,
        )
        if process.returncode != 0:
            stderr = process.stderr.decode("utf-8", errors="replace")
            raise RuntimeError(f"ffmpeg silence pad failed: {stderr.strip()}")
        return process.stdout

    async def _ensure_voice_loaded(self, voice_name: str, force_reload: bool = False) -> None:
        """Load requested voice if it is not already loaded."""
        async with self._load_lock:
            if force_reload:
                self.voice = None
                self.voice_name = None

            if self.voice is not None and self.voice_name == voice_name:
                return

            try:
                from piper import PiperVoice
            except ImportError as e:
                raise RuntimeError(
                    "piper not available. Install with: pip install piper-tts"
                ) from e

            self.models_dir.mkdir(parents=True, exist_ok=True)

            model_file = self.models_dir / f"{voice_name}.onnx"
            config_file = self.models_dir / f"{voice_name}.onnx.json"

            if not model_file.exists() or not config_file.exists():
                self._logger.info("Downloading Piper voice: %s", voice_name)
                await self._download_voice(voice_name, self.models_dir)

            self._logger.info("Loading Piper voice: %s", voice_name)
            self.voice = PiperVoice.load(str(model_file))
            self.voice_name = voice_name
            self.sample_rate = self.voice.config.sample_rate
            self._logger.info(
                "Piper voice ready: %s @ %sHz", self.voice_name, self.sample_rate
            )

    async def _download_voice(self, voice_name: str, models_dir: Path) -> None:
        """Download voice model from Piper."""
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
    ) -> bytes:
        """Synthesize speech from text and return WAV bytes."""
        _ = prompt_audio
        _ = prompt_text
        if not text or not text.strip():
            raise ValueError("Text input is empty")
        text = self._normalize_text(text, language=language)

        selected_voice = self._resolve_voice(language=language, voice=voice)
        try:
            await self._ensure_voice_loaded(selected_voice)
        except Exception as e:
            if (
                self._is_unsupported_phoneme_error(e)
                and selected_voice != self.default_voice
                and not voice
            ):
                self._logger.warning(
                    "Voice '%s' is incompatible with current piper (%s); "
                    "falling back to default '%s'",
                    selected_voice,
                    e,
                    self.default_voice,
                )
                await self._ensure_voice_loaded(self.default_voice)
            else:
                raise

        def generate() -> bytes:
            from piper.config import SynthesisConfig

            syn_config = SynthesisConfig(length_scale=self.length_scale)
            pcm_data = b"".join(
                chunk.audio_int16_bytes
                for chunk in self.voice.synthesize(text, syn_config=syn_config)
            )
            return pcm_data

        async def run_generate_once() -> bytes:
            loop = asyncio.get_running_loop()
            async with self._synthesize_lock:
                return await loop.run_in_executor(None, generate)

        last_error: Optional[Exception] = None
        raw_audio: Optional[bytes] = None
        for attempt in range(1, self.max_retry_attempts + 1):
            try:
                raw_audio = await run_generate_once()
                break
            except Exception as e:
                if not self._is_recoverable_onnx_error(e):
                    raise
                last_error = e
                if attempt >= self.max_retry_attempts:
                    break

                self._logger.warning(
                    "Transient Piper inference error for voice '%s' (attempt %s/%s): %s. Reload and retry.",
                    selected_voice,
                    attempt,
                    self.max_retry_attempts,
                    e,
                )
                await self._ensure_voice_loaded(selected_voice, force_reload=True)
                await asyncio.sleep(min(0.1 * attempt, 0.3))

        if raw_audio is None:
            raise RuntimeError(
                f"Piper synthesis failed after {self.max_retry_attempts} attempts: {last_error}"
            )

        wav_buffer = io.BytesIO()
        with wave.open(wav_buffer, "wb") as wav_file:
            wav_file.setnchannels(1)
            wav_file.setsampwidth(2)
            wav_file.setframerate(self.sample_rate)
            wav_file.writeframes(raw_audio)
        wav_bytes = wav_buffer.getvalue()

        loop = asyncio.get_running_loop()
        try:
            wav_bytes = await loop.run_in_executor(
                None,
                lambda: self._pad_silence_ffmpeg(
                    wav_bytes,
                    self.head_silence_seconds,
                    self.tail_silence_seconds,
                ),
            )
        except Exception as e:
            self._logger.warning(
                "ffmpeg silence pad failed, fallback to PCM pad (%s): %s",
                self.voice_name,
                e,
            )
            wav_bytes = self._pad_silence_pcm(
                wav_bytes,
                self.head_silence_seconds,
                self.tail_silence_seconds,
            )

        return wav_bytes

    async def cleanup(self) -> None:
        """Cleanup resources."""
        if self.voice is not None:
            self.voice = None
            self.voice_name = None


if __name__ == "__main__":
    async def _debug_main() -> None:
        logging.basicConfig(level=logging.INFO)
        model = PiperTTSModel()
        output_path = Path(
            os.getenv("PIPER_DEBUG_OUTPUT_WAV", "./piper_voices/debug_output.wav")
        )
        try:
            await model.initialize()
            wav_bytes = await model.synthesize(
                text="你好，我是一名人工智能程序员，我正在和你一起工作",
                language="zh",
            )
            output_path.parent.mkdir(parents=True, exist_ok=True)
            output_path.write_bytes(wav_bytes)
            print(f"voice_name={model.voice_name}")
            print(f"sample_rate={model.sample_rate}")
            print(f"wav_bytes={len(wav_bytes)}")
            print(f"saved_wav={output_path.resolve()}")
        finally:
            await model.cleanup()

    asyncio.run(_debug_main())