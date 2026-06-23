import os
import io
import asyncio
from typing import Optional
import torch
import soundfile as sf
from omnivoice import OmniVoice

class OmniVoiceTTSModel:
    """OmniVoice TTS Provider wrapper class"""
    
    def __init__(self) -> None:
        self.model_path = os.getenv("OMNIVOICE_MODEL_PATH", "k2-fsa/OmniVoice")
        self.device = os.getenv("OMNIVOICE_DEVICE", "cuda" if torch.cuda.is_available() else "cpu")
        self.dtype_str = os.getenv("OMNIVOICE_DTYPE", "float16")
        self.load_asr_str = os.getenv("OMNIVOICE_LOAD_ASR", "1")
        self.asr_model_name = os.getenv("OMNIVOICE_ASR_MODEL_NAME", "openai/whisper-large-v3-turbo")
        self.model = None

    async def initialize(self) -> None:
        dtype = torch.float16 if self.dtype_str == "float16" else torch.float32
        load_asr = self.load_asr_str.strip().lower() in {"1", "true", "yes", "on"}
        self.model = OmniVoice.from_pretrained(
            self.model_path,
            device_map=self.device,
            dtype=dtype,
            load_asr=load_asr,
            asr_model_name=self.asr_model_name
        )

    async def synthesize(
        self,
        text: str,
        ref_audio: Optional[str] = None,
        ref_text: Optional[str] = None,
        instruct: Optional[str] = None,
        language: Optional[str] = None,
        num_step: int = 32,
        guidance_scale: float = 2.0,
        speed: float = 1.0,
        duration: Optional[float] = None,
        **kwargs,
    ) -> bytes:
        if not self.model:
            raise RuntimeError("OmniVoice model has not been initialized.")

        loop = asyncio.get_running_loop()
        def run_generation():
            return self.model.generate(
                text=text,
                ref_audio=ref_audio,
                ref_text=ref_text,
                instruct=instruct,
                language=language,
                num_step=num_step,
                guidance_scale=guidance_scale,
                speed=speed,
                duration=duration,
                **kwargs
            )

        audios = await loop.run_in_executor(None, run_generation)
        
        out_buffer = io.BytesIO()
        sf.write(out_buffer, audios[0], self.model.sampling_rate, format='WAV')
        return out_buffer.getvalue()

    async def cleanup(self) -> None:
        self.model = None
        import gc
        gc.collect()
        if torch.cuda.is_available():
            torch.cuda.empty_cache()
