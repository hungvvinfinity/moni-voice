import asyncio
import os
import logging
import base64
import io
import wave
import audioop
import gzip
from typing import Optional
from queue_handler import QueueHandler
from lang_dict import LANG_CODES
from models.kokoro_tts import KokoroTTSModel
from models.piper_tts import PiperTTSModel
from models.mms_tts import MMSTTSModel
from models.process_tts import ProcessTTS
import time
from dotenv import load_dotenv

load_dotenv()

try:
    import setproctitle  # type: ignore[reportMissingImports]
except ImportError:  # pragma: no cover
    setproctitle = None



logging.basicConfig(
    level=getattr(logging, os.getenv('LOG_LEVEL', 'INFO').upper()),
    format='%(asctime)s - %(name)s - %(levelname)s - %(message)s'
)
logger = logging.getLogger(__name__)
OUTPUT_SAMPLE_RATE = int(os.getenv("TTS_OUTPUT_SAMPLE_RATE", "22050"))
TTS_PRE_RESAMPLE_TAIL_SILENCE_MS = int(os.getenv("TTS_PRE_RESAMPLE_TAIL_SILENCE_MS", "220"))
TTS_OUTPUT_TAIL_SILENCE_MS = int(os.getenv("TTS_OUTPUT_TAIL_SILENCE_MS", "180"))
TTS_AUDIO_COMPRESSION = os.getenv("TTS_AUDIO_COMPRESSION", "gzip").strip().lower()
TTS_AUDIO_GZIP_LEVEL = int(os.getenv("TTS_AUDIO_GZIP_LEVEL", "3"))
KOKORO_WARMUP_LANGS = [
    item.strip()
    for item in os.getenv(
        "KOKORO_WARMUP_LANGS",
        "ja,ko",
    ).split(",")
    if item.strip()
]

piper_model = PiperTTSModel()
mms_model = MMSTTSModel()
kokoro_model = KokoroTTSModel()
process_tts = ProcessTTS(
    piper_model=piper_model,
    mms_model=mms_model,
    kokoro_model=kokoro_model,
)


class PiperTTSWorker:
    """Worker for routed TTS requests."""

    def __init__(self):
        self.queue = QueueHandler()

    @staticmethod
    def _normalize_lang_code(language: Optional[str]) -> str:
        normalized = str(language or "en").strip().lower()
        return normalized.split("-", 1)[0].split("_", 1)[0]

    @staticmethod
    def _normalize_text_for_tts(text: str, lang_code: str) -> str:
        """
        Keep original text semantics; do not inject punctuation.
        Tail clipping is handled by audio silence padding.
        """
        _ = lang_code
        normalized = (text or "").strip()
        return " ".join(normalized.split())

    @staticmethod
    def _resample_wav(wav_bytes: bytes, target_rate: int) -> tuple[bytes, int]:
        """
        Resample PCM WAV bytes to a common sample rate.
        Returns (wav_bytes, sample_rate_used).
        """
        if target_rate <= 0:
            return wav_bytes, 0

        with wave.open(io.BytesIO(wav_bytes), "rb") as src_wav:
            channels = src_wav.getnchannels()
            sample_width = src_wav.getsampwidth()
            src_rate = src_wav.getframerate()
            pcm_data = src_wav.readframes(src_wav.getnframes())

        if src_rate == target_rate:
            return wav_bytes, src_rate

        converted, _ = audioop.ratecv(
            pcm_data,
            sample_width,
            channels,
            src_rate,
            target_rate,
            None,
        )
        out_buffer = io.BytesIO()
        with wave.open(out_buffer, "wb") as dst_wav:
            dst_wav.setnchannels(channels)
            dst_wav.setsampwidth(sample_width)
            dst_wav.setframerate(target_rate)
            dst_wav.writeframes(converted)

        return out_buffer.getvalue(), target_rate

    @staticmethod
    def _encode_audio_base64(audio_bytes: bytes) -> tuple[str, str, int, int]:
        """
        Encode audio payload to base64 with optional gzip compression.
        Returns (audio_base64, audio_encoding, payload_size, original_size).
        """
        original_size = len(audio_bytes)
        payload_bytes = audio_bytes
        audio_encoding = "identity"

        if TTS_AUDIO_COMPRESSION == "gzip":
            gzip_level = max(1, min(9, TTS_AUDIO_GZIP_LEVEL))
            compressed = gzip.compress(audio_bytes, compresslevel=gzip_level)
            # Keep compressed payload only when it is actually smaller.
            if len(compressed) < original_size:
                payload_bytes = compressed
                audio_encoding = "gzip"

        return (
            base64.b64encode(payload_bytes).decode("utf-8"),
            audio_encoding,
            len(payload_bytes),
            original_size,
        )

    @staticmethod
    def _append_tail_silence(wav_bytes: bytes, silence_ms: int) -> bytes:
        """
        Append trailing silence to avoid end-word clipping on some players/decoders.
        """
        if silence_ms <= 0:
            return wav_bytes

        with wave.open(io.BytesIO(wav_bytes), "rb") as src_wav:
            channels = src_wav.getnchannels()
            sample_width = src_wav.getsampwidth()
            sample_rate = src_wav.getframerate()
            pcm_data = src_wav.readframes(src_wav.getnframes())

        silence_frames = max(1, int(sample_rate * silence_ms / 1000))
        silence_bytes = b"\x00" * (silence_frames * channels * sample_width)

        out_buffer = io.BytesIO()
        with wave.open(out_buffer, "wb") as dst_wav:
            dst_wav.setnchannels(channels)
            dst_wav.setsampwidth(sample_width)
            dst_wav.setframerate(sample_rate)
            dst_wav.writeframes(pcm_data + silence_bytes)
        return out_buffer.getvalue()

    async def handle_request(self, message: dict):
        t0 = time.time()
        request_id = message.get("request_id", "unknown")
        language = message.get("language", message.get("lang", "en"))
        voice = message.get("voice", None)
        prompt_audio = message.get("prompt_audio", None)
        prompt_text = message.get("prompt_text", None)
        text_input = message.get("text")
        model_name = str(message.get("model", "")).strip().lower() or "auto"

        try:
            lang_code = self._normalize_lang_code(language)
            if lang_code not in LANG_CODES:
                raise ValueError(
                    f"Unsupported language '{language}'. Supported ISO 639-1: "
                    f"{', '.join(sorted(LANG_CODES.keys()))}"
                )

            required_fields = {"request_id": request_id}
            missing_fields = [
                field for field, value in required_fields.items() if not value
            ]
            if missing_fields:
                raise ValueError(f"Missing required fields: {', '.join(missing_fields)}")

            if not isinstance(text_input, str) or not text_input.strip():
                raise ValueError("Missing required field: text")

            route = process_tts.resolve_route(lang_code)
            if route.engine == "piper":
                model_engine = piper_model
            elif route.engine == "mms":
                model_engine = mms_model
            else:
                model_engine = kokoro_model
            
            normalized_text = self._normalize_text_for_tts(text_input, lang_code)
            wav_bytes = await process_tts.synthesize(
                text=normalized_text,
                language=lang_code,
                voice=voice,
                prompt_audio=prompt_audio,
                prompt_text=prompt_text,
            )
            # Append silence before resampling, so any resampler edge-loss affects silence.
            wav_bytes = self._append_tail_silence(
                wav_bytes,
                TTS_PRE_RESAMPLE_TAIL_SILENCE_MS,
            )
            try:
                wav_bytes, output_rate = self._resample_wav(wav_bytes, OUTPUT_SAMPLE_RATE)
            except Exception as resample_error:
                logger.warning(
                    "Resample failed, keep original WAV (%s): %s",
                    request_id,
                    resample_error,
                )
                output_rate = 0

            if not output_rate:
                output_rate = model_engine.sample_rate

            try:
                wav_bytes = self._append_tail_silence(
                    wav_bytes,
                    TTS_OUTPUT_TAIL_SILENCE_MS,
                )
            except Exception as silence_error:
                logger.warning(
                    "Append tail silence failed (%s): %s",
                    request_id,
                    silence_error,
                )

            selected_model = route.engine
            selected_voice = model_engine.voice_name
            audio_base64, audio_encoding, payload_size, original_size = self._encode_audio_base64(
                wav_bytes
            )
            # Save the audio to a file
            with open("audio.wav", "wb") as f:
                f.write(wav_bytes)

            t1 = time.time()
            result = {
                "request_id": request_id,
                "status": "success",
                "time_taken": t1 - t0,
                "is_success": True,
                "model": selected_model,
                "language": language,
                "voice": selected_voice,
                "text": normalized_text,
                "audio_base64": audio_base64,
                "audio_format": "wav",
                "audio_encoding": audio_encoding,
                "sample_rate": output_rate,
                "audio_size_bytes": payload_size,
                "audio_original_size_bytes": original_size,
                "metadata": message,
            }
            return result
        except Exception as e:
            logger.error(f"Error processing message: {e}")
            t1 = time.time()
            return {
                "request_id": request_id,
                "status": "error",
                "is_success": False,
                "time_taken": t1 - t0,
                "model": model_name,
                "language": language,
                "voice": voice,
                "text": text_input,
                "error_status": str(e),
                "metadata": message,
            }

    async def run(self):
        """Run the worker - main entry point"""
        if setproctitle:
            setproctitle.setproctitle("TTS Worker")
        logger.info("🚀 Starting TTS Worker...")

        try:
            await piper_model.initialize()
            for warmup_lang in KOKORO_WARMUP_LANGS:
                try:
                    t_start = time.time()
                    await kokoro_model.warmup_language(warmup_lang)
                    logger.info(
                        "✅ Kokoro warmup done for %s in %.2fs",
                        warmup_lang,
                        time.time() - t_start,
                    )
                except Exception as warmup_error:
                    logger.warning("⚠️ Kokoro warmup failed for %s: %s", warmup_lang, warmup_error)
            await self.queue.consume_messages_with_timeout_protection(self.handle_request)
            logger.info("✅ Worker ready, waiting for messages...")
            await asyncio.Event().wait()
        except KeyboardInterrupt:
            logger.info("🛑 Shutting down...")
        finally:
            await piper_model.cleanup()
            await mms_model.cleanup()
            await kokoro_model.cleanup()
            await self.queue.close()


async def main():
    """Main entry point"""
    worker = PiperTTSWorker()
    await worker.run()


if __name__ == "__main__":
    asyncio.run(main())
