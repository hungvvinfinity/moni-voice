"""
Piper TTS provider using the official piper library directly.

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
from piper.download_voices import download_voice


class PiperTTSModel:
    """Thin async adapter around piper's native voice APIs."""

    def __init__(self) -> None:
        self._logger = logging.getLogger(__name__)
        self.models_dir = Path(os.getenv("PIPER_MODELS_DIR", "./piper_voices"))
        self.default_voice = os.getenv("PIPER_VOICE", "en_US-lessac-medium")
        self.voice_map_path = Path(__file__).resolve().parent.parent / "piper_voice_map.json"
        self.voice_map = self._load_voice_map()

        self._voices: dict[str, PiperVoice] = {}
        self.voice_name: Optional[str] = None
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

    def _load_voice_sync(self, voice_name: str) -> PiperVoice:
        self.models_dir.mkdir(parents=True, exist_ok=True)
        model_file = self.models_dir / f"{voice_name}.onnx"
        config_file = self.models_dir / f"{voice_name}.onnx.json"

        if not model_file.exists() or not config_file.exists():
            download_voice(voice_name, self.models_dir, force_redownload=False)

        self._logger.info("Loading Piper voice: %s", voice_name)
        return PiperVoice.load(str(model_file), str(config_file), use_cuda=False)

    async def _ensure_voice_loaded(self, voice_name: str) -> PiperVoice:
        async with self._load_lock:
            if voice_name in self._voices:
                voice = self._voices[voice_name]
            else:
                loop = asyncio.get_running_loop()
                try:
                    voice = await loop.run_in_executor(None, self._load_voice_sync, voice_name)
                except Exception as e:
                    raise RuntimeError(f"Failed to load voice '{voice_name}': {e}") from e
                self._voices[voice_name] = voice

            self.voice_name = voice_name
            self.sample_rate = voice.config.sample_rate
            return voice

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
        loaded_voice = await self._ensure_voice_loaded(selected_voice)
        loop = asyncio.get_running_loop()

        def _synthesize_wav_bytes() -> bytes:
            wav_buffer = io.BytesIO()
            with wave.open(wav_buffer, "wb") as wav_file:
                loaded_voice.synthesize_wav(text.strip(), wav_file)
            return wav_buffer.getvalue()

        return await loop.run_in_executor(None, _synthesize_wav_bytes)

    async def cleanup(self) -> None:
        self._voices.clear()
        self.voice_name = None