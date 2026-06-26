import asyncio
import os
import torch
from models.omnivoice_tts import OmniVoiceTTSModel

async def run_demo():
    print("Checking CUDA availability...")
    print(f"CUDA Available: {torch.cuda.is_available()}")
    if torch.cuda.is_available():
        print(f"Device Name: {torch.cuda.get_device_name(0)}")
        
    print("\nInitializing OmniVoice model (this might take a few moments)...")
    # Load model configuration from .env if present
    os.environ["OMNIVOICE_DEVICE"] = "cuda" if torch.cuda.is_available() else "cpu"
    os.environ["OMNIVOICE_DTYPE"] = "float16" if torch.cuda.is_available() else "float32"
    
    model = OmniVoiceTTSModel()
    await model.initialize()
    
    # 1. Voice Design Demo (Vietnamese)
    print("\n--- Running Voice Design Demo ---")
    design_text = "Xin chào, đây là bản thử nghiệm thiết kế giọng nói của hệ thống Omni Voice."
    print(f"Synthesizing: '{design_text}'")
    
    try:
        design_audio = await model.synthesize(
            text=design_text,
            instruct="female, natural Vietnamese tone",
            language="vi",
            num_step=32,
            guidance_scale=2.0
        )
        
        with open("demo_design_output.wav", "wb") as f:
            f.write(design_audio)
        print("🎉 Saved voice design output to 'demo_design_output.wav'")
    except Exception as e:
        print(f"❌ Voice design synthesis failed: {e}")

    # 2. Voice Clone Demo (English)
    print("\n--- Running Voice Cloning Demo ---")
    clone_text = "Hello! This is a zero-shot voice cloning demo using Omni Voice."
    ref_audio = "en_woman.wav"
    
    if os.path.exists(ref_audio):
        print(f"Synthesizing: '{clone_text}' cloning from '{ref_audio}'")
        try:
            clone_audio = await model.synthesize(
                text=clone_text,
                ref_audio=ref_audio,
                ref_text="the device would work during the day as well if you took steps to either block direct sunlight or point it away from the sun.",
                language="en",
                num_step=32,
                guidance_scale=2.0
            )
            with open("demo_clone_output.wav", "wb") as f:
                f.write(clone_audio)
            print("🎉 Saved voice cloning output to 'demo_clone_output.wav'")
        except Exception as e:
            print(f"❌ Voice cloning synthesis failed: {e}")
    else:
        print(f"⚠️ Reference audio '{ref_audio}' not found. Skipping clone demo.")
        
    await model.cleanup()
    print("\nDemo finished successfully!")

if __name__ == "__main__":
    asyncio.run(run_demo())
