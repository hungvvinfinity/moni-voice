"""
Process TTS router.

Route language to one of 3 engines:
- Kokoro: ja, ko
- MMS: gu, he, tl, th
- Piper: all remaining languages in LANG_CODES
"""

from __future__ import annotations

from dataclasses import dataclass
import logging
import os
from typing import Optional

from lang_dict import LANG_CODES
from models.kokoro_tts import KokoroTTSModel
from models.mms_tts import MMSTTSModel
from models.piper_tts import PiperTTSModel


@dataclass(frozen=True)
class RouteConfig:
    engine: str
    language: str
    voice: Optional[str] = None


class ProcessTTS:
    """Combine Piper/MMS/Kokoro and route by language config."""

    # Requested config:
    # Kokoro handles Japanese
    confkokoro = {
        "ja": {"language": "ja", "voice": "af_heart"},
    }

    # MMS handles Korean/Gujarati/Hebrew/Tagalog/Thai
    confmms = {
        # "en": {"language": "en", "voice": "eng"},
        "ko": {"language": "kor", "voice": "kor"},
        "gu": {"language": "guj", "voice": "guj"},
        "he": {"language": "heb", "voice": "heb"},
        "tl": {"language": "tgl", "voice": "tgl"},
        "th": {"language": "tha", "voice": "tha"},
        # "zh": {"language": "zh", "voice": "zh"},
    }

    def __init__(
        self,
        piper_model: Optional[PiperTTSModel] = None,
        mms_model: Optional[MMSTTSModel] = None,
        kokoro_model: Optional[KokoroTTSModel] = None,
    ) -> None:
        self._logger = logging.getLogger(__name__)
        self.piper_model = piper_model or PiperTTSModel()
        self.mms_model = mms_model or MMSTTSModel()
        self.kokoro_model = kokoro_model or KokoroTTSModel()
        self.enable_mms_fallback_to_piper = (
            os.getenv("TTS_MMS_FALLBACK_TO_PIPER", "1").strip().lower()
            in {"1", "true", "yes", "on"}
        )
        reserved_langs = set(self.confkokoro) | set(self.confmms)
        self.confpiper = {
            code: {"language": code}
            for code in LANG_CODES
            if code not in reserved_langs
        }

    @staticmethod
    def _normalize_lang_code(language: Optional[str]) -> str:
        normalized = str(language or "").strip().lower()
        return normalized.split("-", 1)[0].split("_", 1)[0]

    def resolve_route(self, language: str) -> RouteConfig:
        """Return route configuration for a given ISO 639-1 language."""
        lang_code = self._normalize_lang_code(language)
        if lang_code not in LANG_CODES:
            raise ValueError(
                f"Unsupported language '{language}'. Supported ISO 639-1: "
                f"{', '.join(sorted(LANG_CODES.keys()))}"
            )

        if lang_code in self.confkokoro:
            config = self.confkokoro[lang_code]
            return RouteConfig(
                engine="kokoro",
                language=config["language"],
                voice=config.get("voice"),
            )

        if lang_code in self.confmms:
            config = self.confmms[lang_code]
            return RouteConfig(
                engine="mms",
                language=config["language"],
                voice=config.get("voice"),
            )

        config = self.confpiper[lang_code]
        return RouteConfig(
            engine="piper",
            language=config["language"],
            voice=self.piper_model.voice_map.get(lang_code),
        )

    async def synthesize(
        self,
        text: str,
        language: str,
        voice: Optional[str] = None,
        prompt_audio: Optional[str] = None,
        prompt_text: Optional[str] = None,
        trace_id: Optional[str] = None,
    ) -> bytes:
        """
        Synthesize speech with routed engine.

        If `voice` is provided by caller, it overrides configured voice.
        """
        if not isinstance(text, str) or not text.strip():
            raise ValueError("Text input is empty")

        route = self.resolve_route(language)
        final_voice = voice if voice else route.voice

        if route.engine == "kokoro":
            return await self.kokoro_model.synthesize(
                text=text,
                language=route.language,
                voice=final_voice,
                prompt_audio=prompt_audio,
                prompt_text=prompt_text,
                trace_id=trace_id,
            )

        if route.engine == "mms":
            try:
                return await self.mms_model.synthesize(
                    text=text,
                    language=route.language,
                    voice=final_voice,
                    prompt_audio=prompt_audio,
                    prompt_text=prompt_text,
                    trace_id=trace_id,
                )
            except Exception as exc:
                msg = str(exc).lower()
                should_fallback = (
                    self.enable_mms_fallback_to_piper
                    and (
                        "narrow(): length must be non-negative" in msg
                        or "non-roman" in msg
                        or "uroman" in msg
                    )
                )
                if not should_fallback:
                    raise

                self._logger.warning(
                    "MMS failed for language=%s (%s). Falling back to Piper.",
                    language,
                    exc,
                )
                # language here is original ISO-639-1 from worker (e.g. "ko")
                return await self.piper_model.synthesize(
                    text=text,
                    language=language,
                    voice=None,
                    prompt_audio=prompt_audio,
                    prompt_text=prompt_text,
                )

        return await self.piper_model.synthesize(
            text=text,
            language=route.language,
            voice=final_voice,
            prompt_audio=prompt_audio,
            prompt_text=prompt_text,
        )

    async def cleanup(self) -> None:
        """Cleanup all TTS models."""
        await self.piper_model.cleanup()
        await self.mms_model.cleanup()
        await self.kokoro_model.cleanup()
