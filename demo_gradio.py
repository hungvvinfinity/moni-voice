import asyncio
import hashlib
import json
import os
import tempfile
import time
import traceback

# Must set BEFORE importing cache_db (it reads POSTGRES_URL at import time)
os.environ["POSTGRES_URL"] = "postgresql://omnivoice:omnivoice@localhost:5432/omnivoice_cache"

import torch
import gradio as gr
from dotenv import load_dotenv
from models.omnivoice_tts import OmniVoiceTTSModel
from cache_db import cache_db

load_dotenv()

# Global model instance
model = None

# Defaults from worker
DEFAULT_REF_AUDIO = os.getenv("OMNIVOICE_DEFAULT_REF_AUDIO", "en_woman.wav")
DEFAULT_REF_TEXT = "The device would work during the day as well if you took steps to either block direct sunlight or point it away from the sun."


async def get_model():
    global model
    if model is None:
        print("⏳ Initializing OmniVoice model...")
        os.environ.setdefault("OMNIVOICE_DEVICE", "cuda" if torch.cuda.is_available() else "cpu")
        os.environ.setdefault("OMNIVOICE_DTYPE", "float16" if torch.cuda.is_available() else "float32")
        model = OmniVoiceTTSModel()
        await model.initialize()
        await cache_db.connect()
        print("✅ OmniVoice model + cache loaded.")
    return model


def _build_cache_key(params: dict) -> str:
    """Build MD5 cache key identical to the worker."""
    raw = json.dumps(params, sort_keys=True)
    return hashlib.md5(raw.encode("utf-8")).hexdigest()


def _save_wav(wav_bytes: bytes) -> str:
    f = tempfile.NamedTemporaryFile(delete=False, suffix=".wav")
    f.write(wav_bytes)
    f.close()
    return f.name


async def run_voice_design(text, instruct, language, num_step, guidance_scale, speed):
    if not text or not text.strip():
        return None, "⚠️ Vui lòng nhập text."
    try:
        m = await get_model()
        num_step, guidance_scale, speed = int(num_step), float(guidance_scale), float(speed)

        cache_params = {
            "text": text, "ref_audio": None, "ref_text": None,
            "instruct": instruct, "language": language,
            "num_step": num_step, "guidance_scale": guidance_scale,
            "speed": speed, "duration": None,
        }
        cache_key = _build_cache_key(cache_params)

        # Check cache
        print(f"[Design] Checking cache key={cache_key[:12]}... text='{text[:40]}'")
        _, cached_bytes = await cache_db.get_cache(cache_key)
        if cached_bytes:
            print(f"[Design] ✅ Cache HIT — key={cache_key[:12]}")
            return _save_wav(cached_bytes), f"📦 [CACHE] — lấy từ cache (key: {cache_key[:12]}…)"

        print(f"[Design] ❌ Cache MISS — generating...")
        t0 = time.time()
        wav_bytes = await m.synthesize(
            text=text, instruct=instruct, language=language,
            num_step=num_step, guidance_scale=guidance_scale, speed=speed,
        )
        gen_time = time.time() - t0

        # Save to cache
        await cache_db.set_cache(cache_key, language, text, "gradio", audio_data=wav_bytes)
        print(f"[Design] 💾 Saved to cache — key={cache_key[:12]}")

        return _save_wav(wav_bytes), f"🆕 [GEN MỚI] — {gen_time:.2f}s (đã lưu cache)"
    except Exception as e:
        return None, f"❌ Error: {e}\n\n{traceback.format_exc()}"


async def run_voice_cloning(text, language, num_step, guidance_scale, speed):
    if not text or not text.strip():
        return None, "⚠️ Vui lòng nhập text."
    try:
        m = await get_model()
        num_step, guidance_scale, speed = int(num_step), float(guidance_scale), float(speed)

        cache_params = {
            "text": text, "ref_audio": DEFAULT_REF_AUDIO,
            "ref_text": DEFAULT_REF_TEXT, "instruct": None,
            "language": language, "num_step": num_step,
            "guidance_scale": guidance_scale, "speed": speed, "duration": None,
        }
        cache_key = _build_cache_key(cache_params)

        # Check cache
        print(f"[Clone] Checking cache key={cache_key[:12]}... text='{text[:40]}'")
        _, cached_bytes = await cache_db.get_cache(cache_key)
        if cached_bytes:
            print(f"[Clone] ✅ Cache HIT — key={cache_key[:12]}")
            return _save_wav(cached_bytes), f"📦 [CACHE] — lấy từ cache (key: {cache_key[:12]}…)"

        print(f"[Clone] ❌ Cache MISS — generating...")
        t0 = time.time()
        wav_bytes = await m.synthesize(
            text=text, ref_audio=DEFAULT_REF_AUDIO, ref_text=DEFAULT_REF_TEXT,
            language=language, num_step=num_step,
            guidance_scale=guidance_scale, speed=speed,
        )
        gen_time = time.time() - t0

        # Save to cache
        await cache_db.set_cache(cache_key, language, text, "gradio", audio_data=wav_bytes)
        print(f"[Clone] 💾 Saved to cache — key={cache_key[:12]}")

        return _save_wav(wav_bytes), f"🆕 [GEN MỚI] — {gen_time:.2f}s (đã lưu cache)"
    except Exception as e:
        return None, f"❌ Error: {e}\n\n{traceback.format_exc()}"


# ── UI ───────────────────────────────────────────────────────────────────────
theme = gr.themes.Soft(
    primary_hue="violet",
    secondary_hue="indigo",
    neutral_hue="slate",
).set(
    button_primary_background_fill="*primary_500",
    button_primary_background_fill_hover="*primary_600",
    button_primary_text_color="white",
    body_background_fill="*neutral_50",
    body_background_fill_dark="*neutral_950",
)

with gr.Blocks(theme=theme, title="OmniVoice TTS Demo") as demo:
    gr.HTML("""
        <div style="text-align:center; margin-bottom:20px;">
            <h1 style="color:#6d28d9; font-size:2.5rem; font-weight:800; margin-bottom:5px;">
                🎙️ OmniVoice Demo
            </h1>
            <p style="color:#4b5563; font-size:1.1rem;">
                Zero-Shot Voice Cloning &amp; Voice Design — Direct Worker Call
            </p>
        </div>
    """)

    with gr.Tabs():
        # ── Voice Design ─────────────────────────────────────────────────
        with gr.TabItem("✨ Voice Design"):
            with gr.Row():
                with gr.Column(scale=3):
                    design_text = gr.Textbox(
                        label="Text to Synthesize",
                        placeholder="Nhập nội dung cần đọc...",
                        value="Xin chào, đây là bản thử nghiệm thiết kế giọng nói của hệ thống Omni Voice.",
                        lines=4,
                    )
                    with gr.Row():
                        design_lang = gr.Dropdown(
                            choices=["vi", "en", "zh"], value="vi", label="Language"
                        )
                        design_instruct = gr.Textbox(
                            label="Voice Style",
                            placeholder="e.g. female, british accent",
                            value="female",
                            info="Supported: female, male, american accent, british accent, whisper, child, elderly …",
                        )
                    with gr.Accordion("Advanced Parameters", open=False):
                        with gr.Row():
                            design_steps = gr.Slider(10, 100, 32, step=1, label="Steps")
                            design_guidance = gr.Slider(0.5, 10.0, 2.0, step=0.1, label="Guidance Scale")
                            design_speed = gr.Slider(0.5, 2.0, 1.0, step=0.1, label="Speed")

                with gr.Column(scale=2):
                    design_output = gr.Audio(label="Generated Audio", type="filepath")
                    design_status = gr.Textbox(label="Status", interactive=False, value="Ready")
                    design_btn = gr.Button("Generate Voice", variant="primary")

            design_btn.click(
                fn=run_voice_design,
                inputs=[design_text, design_instruct, design_lang, design_steps, design_guidance, design_speed],
                outputs=[design_output, design_status],
            )

        # ── Voice Cloning ────────────────────────────────────────────────
        with gr.TabItem("👤 Voice Cloning"):
            with gr.Row():
                with gr.Column(scale=3):
                    clone_text = gr.Textbox(
                        label="Text to Synthesize",
                        placeholder="Nhập nội dung cần đọc...",
                        value="Hello! This is a zero-shot voice cloning demo using Omni Voice.",
                        lines=4,
                    )
                    clone_lang = gr.Dropdown(
                        choices=["en", "vi", "zh"], value="en", label="Language"
                    )
                    with gr.Accordion("Advanced Parameters", open=False):
                        with gr.Row():
                            clone_steps = gr.Slider(10, 100, 32, step=1, label="Steps")
                            clone_guidance = gr.Slider(0.5, 10.0, 2.0, step=0.1, label="Guidance Scale")
                            clone_speed = gr.Slider(0.5, 2.0, 1.0, step=0.1, label="Speed")

                with gr.Column(scale=2):
                    clone_output = gr.Audio(label="Generated Audio", type="filepath")
                    clone_status = gr.Textbox(label="Status", interactive=False, value="Ready")
                    clone_btn = gr.Button("Clone Voice", variant="primary")

            clone_btn.click(
                fn=run_voice_cloning,
                inputs=[clone_text, clone_lang, clone_steps, clone_guidance, clone_speed],
                outputs=[clone_output, clone_status],
            )


if __name__ == "__main__":
    demo.queue().launch(server_name="0.0.0.0", server_port=7860, share=True)
