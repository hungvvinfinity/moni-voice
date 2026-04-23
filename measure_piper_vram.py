#!/usr/bin/env python3
import argparse
import io
import json
import os
import sys
import time
import wave
from pathlib import Path

from piper import PiperVoice


def mib(x: int) -> float:
    return x / (1024 * 1024)


def get_vram_used_bytes(gpu_index: int) -> int:
    import pynvml  # pip install nvidia-ml-py

    pynvml.nvmlInit()
    try:
        handle = pynvml.nvmlDeviceGetHandleByIndex(gpu_index)
        mem = pynvml.nvmlDeviceGetMemoryInfo(handle)
        return int(mem.used)
    finally:
        pynvml.nvmlShutdown()


def ensure_voice_files(voice_name: str, models_dir: Path) -> tuple[Path, Path]:
    model_file = models_dir / f"{voice_name}.onnx"
    config_file = models_dir / f"{voice_name}.onnx.json"

    if model_file.exists() and config_file.exists():
        return model_file, config_file

    # Tự tải nếu chưa có
    from piper.download_voices import download_voice

    print(f"[download] {voice_name}")
    download_voice(voice_name, models_dir, force_redownload=False)

    if not model_file.exists() or not config_file.exists():
        raise FileNotFoundError(f"Missing files for voice={voice_name}")

    return model_file, config_file


def warmup_infer_once(voice: PiperVoice, text: str = "Hello test.") -> None:
    # Một lượt synth để ép allocate thêm buffer runtime (nếu có)
    wav_buffer = io.BytesIO()
    with wave.open(wav_buffer, "wb") as wav_file:
        voice.synthesize_wav(text, wav_file)


def main() -> int:
    parser = argparse.ArgumentParser(description="Measure Piper VRAM usage by loading voices")
    parser.add_argument("--map", default="piper_voice_map.json", help="Path to piper voice map JSON")
    parser.add_argument("--models-dir", default="./piper_voices", help="Directory containing Piper models")
    parser.add_argument("--gpu", type=int, default=0, help="GPU index for NVML")
    parser.add_argument("--langs", default="", help="Comma-separated language keys to test, e.g. vi,en,zh")
    parser.add_argument("--infer-once", action="store_true", help="Run 1 synth call per loaded voice")
    parser.add_argument("--sleep", type=float, default=0.2, help="Sleep seconds after each load")
    args = parser.parse_args()

    map_path = Path(args.map)
    models_dir = Path(args.models_dir)
    models_dir.mkdir(parents=True, exist_ok=True)

    if not map_path.exists():
        print(f"Map file not found: {map_path}", file=sys.stderr)
        return 1

    try:
        import onnxruntime as ort
        providers = ort.get_available_providers()
    except Exception as e:
        print(f"Cannot import onnxruntime: {e}", file=sys.stderr)
        return 1

    if "CUDAExecutionProvider" not in providers:
        print(f"CUDAExecutionProvider not available. Providers={providers}", file=sys.stderr)
        return 2

    voice_map = json.loads(map_path.read_text(encoding="utf-8"))
    if not isinstance(voice_map, dict):
        print("Invalid voice map JSON", file=sys.stderr)
        return 1

    selected_langs = []
    if args.langs.strip():
        selected_langs = [x.strip() for x in args.langs.split(",") if x.strip()]
    else:
        selected_langs = sorted(voice_map.keys())

    pairs = []
    for lang in selected_langs:
        voice_name = voice_map.get(lang)
        if not voice_name:
            print(f"[skip] no voice for lang={lang}")
            continue
        pairs.append((lang, voice_name))

    if not pairs:
        print("No voices selected")
        return 0

    print(f"Testing {len(pairs)} voices on GPU {args.gpu}")
    baseline = get_vram_used_bytes(args.gpu)
    print(f"Baseline VRAM used: {mib(baseline):.2f} MiB")

    loaded = {}  # giữ reference để không bị giải phóng
    prev = baseline
    peak = baseline

    rows = []
    for idx, (lang, voice_name) in enumerate(pairs, start=1):
        try:
            model_file, config_file = ensure_voice_files(voice_name, models_dir)
            v = PiperVoice.load(str(model_file), str(config_file), use_cuda=True)
            loaded[voice_name] = v

            if args.infer_once:
                warmup_infer_once(v, text=f"Language {lang} warmup.")

            time.sleep(args.sleep)
            used = get_vram_used_bytes(args.gpu)
            peak = max(peak, used)

            delta_prev = used - prev
            delta_base = used - baseline
            prev = used

            rows.append((lang, voice_name, used, delta_prev, delta_base, "ok"))
            print(
                f"[{idx:02d}/{len(pairs)}] {lang:>4} {voice_name:<35} "
                f"used={mib(used):8.2f} MiB  +prev={mib(delta_prev):7.2f}  +base={mib(delta_base):8.2f}"
            )
        except Exception as e:
            rows.append((lang, voice_name, None, None, None, f"error: {e}"))
            print(f"[{idx:02d}/{len(pairs)}] {lang:>4} {voice_name:<35} ERROR: {e}")

    final_used = get_vram_used_bytes(args.gpu)
    print("\n=== SUMMARY ===")
    print(f"Voices attempted : {len(pairs)}")
    print(f"Voices loaded    : {sum(1 for r in rows if r[-1] == 'ok')}")
    print(f"Baseline used    : {mib(baseline):.2f} MiB")
    print(f"Final used       : {mib(final_used):.2f} MiB")
    print(f"Peak used        : {mib(peak):.2f} MiB")
    print(f"Increase vs base : {mib(peak - baseline):.2f} MiB")

    return 0


if __name__ == "__main__":
    raise SystemExit(main())