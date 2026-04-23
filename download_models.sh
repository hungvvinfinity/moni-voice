#!/usr/bin/env bash
set -euo pipefail

MODELS_DIR="${PIPER_MODELS_DIR:-./piper_voices}"
MAPPED_ONLY=0
MEDIUM_ONLY=1
ONE_PER_LANGUAGE=1
FORCE=0

usage() {
  cat <<'EOF'
Usage: ./download_model.sh [options]

Download Piper voice models from rhasspy/piper-voices.

Options:
  --models-dir <dir>   Target directory for .onnx/.onnx.json files
                       (default: $PIPER_MODELS_DIR or ./piper_voices)
  --mapped-only        Download only voices listed in piper_voice_map.json
  --all-medium-voices  Download all medium voices (not just 1 voice per language)
  --all-sizes          Download all sizes (x_low/low/medium/high), not only medium
  --force              Re-download files even if they already exist locally
  -h, --help           Show this help

Examples:
  ./download_model.sh
  ./download_model.sh --mapped-only
  ./download_model.sh --all-medium-voices
  ./download_model.sh --all-sizes
  ./download_model.sh --models-dir ./piper_voices --force
EOF
}

while [[ $# -gt 0 ]]; do
  case "$1" in
    --models-dir)
      if [[ $# -lt 2 ]]; then
        echo "Missing value for --models-dir" >&2
        exit 1
      fi
      MODELS_DIR="$2"
      shift 2
      ;;
    --mapped-only)
      MAPPED_ONLY=1
      shift
      ;;
    --all-medium-voices)
      ONE_PER_LANGUAGE=0
      shift
      ;;
    --all-sizes)
      MEDIUM_ONLY=0
      shift
      ;;
    --force)
      FORCE=1
      shift
      ;;
    -h|--help)
      usage
      exit 0
      ;;
    *)
      echo "Unknown option: $1" >&2
      usage
      exit 1
      ;;
  esac
done

mkdir -p "$MODELS_DIR"

python3 - "$MODELS_DIR" "$MAPPED_ONLY" "$MEDIUM_ONLY" "$ONE_PER_LANGUAGE" "$FORCE" <<'PY'
import json
import shutil
import sys
from pathlib import Path

models_dir = Path(sys.argv[1]).resolve()
mapped_only = sys.argv[2] == "1"
medium_only = sys.argv[3] == "1"
one_per_language = sys.argv[4] == "1"
force = sys.argv[5] == "1"
repo_id = "rhasspy/piper-voices"

try:
    from huggingface_hub import hf_hub_download, list_repo_files
except Exception as exc:
    raise SystemExit(
        "Missing dependency huggingface_hub. Install it with:\n"
        "  python3 -m pip install --user huggingface_hub\n"
        f"Original error: {exc}"
    )

repo_type = "model"
try:
    repo_files = list_repo_files(repo_id=repo_id, repo_type=repo_type)
except Exception:
    repo_type = "dataset"
    repo_files = list_repo_files(repo_id=repo_id, repo_type=repo_type)

voice_files = [
    f for f in repo_files
    if f.endswith(".onnx") or f.endswith(".onnx.json")
]

if medium_only:
    voice_files = [f for f in voice_files if "-medium.onnx" in f or "-medium.onnx.json" in f]

if not voice_files:
    raise SystemExit(f"No Piper model files found in {repo_type}:{repo_id}")

selected_files = voice_files
if mapped_only:
    map_path = Path("piper_voice_map.json")
    if not map_path.exists():
        raise SystemExit(f"Cannot find {map_path} for --mapped-only mode")

    data = json.loads(map_path.read_text(encoding="utf-8"))
    if not isinstance(data, dict):
        raise SystemExit("piper_voice_map.json must be a JSON object")

    wanted_voices = sorted({str(v).strip() for v in data.values() if str(v).strip()})
    selected_files = []
    for rf in voice_files:
        base = Path(rf).name
        for voice in wanted_voices:
            if base == f"{voice}.onnx" or base == f"{voice}.onnx.json":
                selected_files.append(rf)
                break

    if not selected_files:
        raise SystemExit("No files matched voices in piper_voice_map.json")
elif medium_only and one_per_language:
    preferred_map = {}
    map_path = Path("piper_voice_map.json")
    if map_path.exists():
        try:
            data = json.loads(map_path.read_text(encoding="utf-8"))
            if isinstance(data, dict):
                preferred_map = {str(k).lower(): str(v).strip() for k, v in data.items() if str(v).strip()}
        except Exception:
            preferred_map = {}

    grouped = {}
    for rf in voice_files:
        base = Path(rf).name
        if base.endswith(".onnx.json"):
            base_voice = base[:-10]
        elif base.endswith(".onnx"):
            base_voice = base[:-5]
        else:
            continue
        lang = base_voice.split("_", 1)[0].lower()
        grouped.setdefault(lang, []).append(rf)

    selected_files = []
    for lang, files in sorted(grouped.items()):
        preferred_voice = preferred_map.get(lang)
        preferred_model_name = f"{preferred_voice}.onnx" if preferred_voice else ""

        model_candidates = sorted(
            [f for f in files if Path(f).name.endswith(".onnx") and "-medium.onnx" in Path(f).name]
        )
        if not model_candidates:
            continue

        model_file = None
        if preferred_model_name:
            for candidate in model_candidates:
                if Path(candidate).name == preferred_model_name:
                    model_file = candidate
                    break
        if model_file is None:
            model_file = model_candidates[0]

        config_file = model_file + ".json"
        selected_files.append(model_file)
        if config_file in files:
            selected_files.append(config_file)

selected_files = sorted(set(selected_files))
print(
    f"[download_model] repo_type={repo_type} total_voice_files={len(voice_files)} selected={len(selected_files)}"
)
print(f"[download_model] target_dir={models_dir}")
print(
    f"[download_model] mode mapped_only={mapped_only} medium_only={medium_only} one_per_language={one_per_language}"
)

ok = 0
skipped = 0
for filename in selected_files:
    dst = models_dir / Path(filename).name

    if dst.exists() and not force:
        skipped += 1
        continue

    downloaded_path = Path(
        hf_hub_download(
            repo_id=repo_id,
            filename=filename,
            repo_type=repo_type,
            force_download=force,
        )
    )

    if downloaded_path.resolve() != dst.resolve():
        dst.parent.mkdir(parents=True, exist_ok=True)
        if dst.exists():
            dst.unlink()
        shutil.copy2(str(downloaded_path), str(dst))

    ok += 1

print(f"[download_model] downloaded={ok} skipped={skipped} done")
PY
