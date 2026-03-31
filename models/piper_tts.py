"""
Simple Piper TTS provider.

Environment variables:
    PIPER_VOICE: Default voice model name (default: en_US-lessac-medium)
    PIPER_MODELS_DIR: Directory for voice models (default: ./piper_voices)
"""

from __future__ import annotations

import asyncio
import io
import json
import logging
import os
import wave
from pathlib import Path
from typing import Optional

from piper import PiperVoice


class PiperTTSModel:
    """Minimal text-to-speech model powered by Piper."""

    def __init__(self) -> None:
        self._logger = logging.getLogger(__name__)
        self.models_dir = Path(os.getenv("PIPER_MODELS_DIR", "./piper_voices"))
        self.default_voice = os.getenv("PIPER_VOICE", "en_US-lessac-medium")
        self.voice_map_path = Path(__file__).resolve().parent.parent / "piper_voice_map.json"
        self.voice_map = self._load_voice_map()

        self.voice_name: Optional[str] = None
        self.voice: Optional[PiperVoice] = None
        self.sample_rate = 22050
        self._load_lock = asyncio.Lock()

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
        async with self._load_lock:
            if self.voice is not None and self.voice_name == voice_name:
                return

            self.models_dir.mkdir(parents=True, exist_ok=True)
            model_file = self.models_dir / f"{voice_name}.onnx"
            config_file = self.models_dir / f"{voice_name}.onnx.json"

            if not model_file.exists() or not config_file.exists():
                await self._download_voice(voice_name, self.models_dir)

            self._logger.info("Loading Piper voice: %s", voice_name)
            self.voice = PiperVoice.load(str(model_file), str(config_file), use_cuda=False)
            self.voice_name = voice_name
            self.sample_rate = self.voice.config.sample_rate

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
    ) -> bytes:
        _ = prompt_audio
        _ = prompt_text

        if not isinstance(text, str) or not text.strip():
            raise ValueError("Text input is empty")

        selected_voice = self._resolve_voice(language=language, voice=voice)
        await self._ensure_voice_loaded(selected_voice)
        assert self.voice is not None

        wav_buffer = io.BytesIO()
        with wave.open(wav_buffer, "wb") as wav_file:
            self.voice.synthesize_wav(text.strip(), wav_file)

        return wav_buffer.getvalue()

    async def cleanup(self) -> None:
        self.voice = None
        self.voice_name = None