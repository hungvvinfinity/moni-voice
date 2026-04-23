"""
Facebook MMS TTS Provider.

Environment variables:
    MMS_DEFAULT_LANGUAGE: ISO 639-3 language code (default: eng)
    MMS_MODEL_ID: Base model id (default: facebook/mms-tts)
    MMS_DEVICE: Torch device (default: auto, prefers cuda)
"""

import asyncio
import gc
import io
import logging
import os
import wave
from typing import Optional


class MMSTTSModel:
    """Text-to-Speech model powered by Facebook MMS."""

    def __init__(self) -> None:
        self._logger = logging.getLogger(__name__)
        self.default_language = os.getenv("MMS_DEFAULT_LANGUAGE", "eng").strip().lower()
        self.model_id = os.getenv("MMS_MODEL_ID", "facebook/mms-tts").strip()
        self.device_name = os.getenv("MMS_DEVICE", "").strip()
        self.voice_name: Optional[str] = None
        self.sample_rate = 16000
        self._tokenizer = None
        self._model = None
        self._load_lock = asyncio.Lock()

    async def initialize(self) -> None:
        """Initialize and preload default MMS checkpoint."""
        await self._ensure_model_loaded(self.default_language)

    async def warmup_language(self, language: str) -> None:
        """Preload a specific MMS language checkpoint."""
        lang_code = self._resolve_language(language=language, voice=None)
        await self._ensure_model_loaded(lang_code)

    def _resolve_language(self, language: str, voice: Optional[str]) -> str:
        """Resolve target language code (voice can override language)."""
        if voice and voice.strip():
            # For MMS, "voice" is treated as explicit ISO 639-3 language code.
            return voice.strip().lower()
        if language and language.strip():
            return language.strip().lower()
        return self.default_language

    def _resolve_model_id(self, language_code: str) -> str:
        """Resolve Hugging Face model id from base id + language."""
        if self.model_id == "facebook/mms-tts":
            return f"facebook/mms-tts-{language_code}"
        return self.model_id

    async def _ensure_model_loaded(self, language_code: str) -> None:
        """Load MMS checkpoint for language if not already loaded."""
        async with self._load_lock:
            if self._model is not None and self.voice_name == language_code:
                return

            try:
                import torch
                from transformers import VitsModel, VitsTokenizer
            except ImportError as e:
                raise RuntimeError(
                    "MMS dependencies missing. Install with: pip install transformers torch"
                ) from e

            model_id = self._resolve_model_id(language_code)
            self._logger.info("Loading MMS model: %s", model_id)

            device = self.device_name
            if not device:
                device = "cuda" if torch.cuda.is_available() else "cpu"

            loop = asyncio.get_running_loop()

            def load_model():
                tokenizer = VitsTokenizer.from_pretrained(model_id)
                model = VitsModel.from_pretrained(model_id)
                model = model.to(device)
                model.eval()
                return tokenizer, model

            tokenizer, model = await loop.run_in_executor(None, load_model)
            self._tokenizer = tokenizer
            self._model = model
            self.voice_name = language_code
            self.sample_rate = int(getattr(model.config, "sampling_rate", 16000))
            self._logger.info(
                "MMS model ready: %s @ %sHz on %s",
                self.voice_name,
                self.sample_rate,
                device,
            )

    async def synthesize(
        self,
        text: str,
        language: str = "eng",
        voice: Optional[str] = None,
        prompt_audio: Optional[str] = None,
        prompt_text: Optional[str] = None,
        trace_id: Optional[str] = None,
    ) -> bytes:
        """Synthesize speech from text and return WAV bytes."""
        _ = prompt_audio
        _ = prompt_text

        if not text or not text.strip():
            raise ValueError("Text input is empty")

        lang_code = self._resolve_language(language=language, voice=voice)
        await self._ensure_model_loaded(lang_code)

        try:
            import numpy as np
            import torch
        except ImportError as e:
            raise RuntimeError(
                "MMS dependencies missing. Install with: pip install numpy torch"
            ) from e

        loop = asyncio.get_running_loop()

        def generate() -> bytes:
            inputs = self._tokenizer(text, return_tensors="pt")
            inputs = {k: v.to(self._model.device) for k, v in inputs.items()}
            with torch.no_grad():
                waveform = self._model(**inputs).waveform

            audio = waveform.squeeze().detach().cpu().numpy()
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
        self._model = None
        self._tokenizer = None
        self.voice_name = None

    async def release_runtime_cache(self) -> None:
        """Release currently loaded MMS checkpoint to reduce VRAM pressure."""
        async with self._load_lock:
            old_model = self._model
            old_tokenizer = self._tokenizer
            self._model = None
            self._tokenizer = None
            self.voice_name = None
            if old_model is not None:
                try:
                    old_model.cpu()
                except Exception:
                    pass
            del old_model
            del old_tokenizer
        gc.collect()
        try:
            import torch

            if torch.cuda.is_available():
                torch.cuda.empty_cache()
        except Exception:
            pass


if __name__ == "__main__":
    async def _debug_main() -> None:
        logging.basicConfig(level=logging.INFO)
        model = MMSTTSModel()
        output_path = os.getenv("MMS_DEBUG_OUTPUT_WAV", "./mms_debug_output.wav")
        try:
            await model.initialize()
            wav_bytes = await model.synthesize(
                text="Hello, this is a test from MMS.",
                language=os.getenv("MMS_DEBUG_LANGUAGE", model.default_language),
            )
            with open(output_path, "wb") as f:
                f.write(wav_bytes)
            print(f"voice_name={model.voice_name}")
            print(f"sample_rate={model.sample_rate}")
            print(f"wav_bytes={len(wav_bytes)}")
            print(f"saved_wav={os.path.abspath(output_path)}")
        finally:
            await model.cleanup()

    asyncio.run(_debug_main())
