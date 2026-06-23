# piper-tts-worker

Asynchronous TTS worker that consumes requests from RabbitMQ, routes by language, and generates WAV audio using three engines:

- `piper` for most languages
- `kokoro` for `ja`
- `mms` for `ko`, `gu`, `he`, `tl`, `th`

## Requirements

- Python 3.10+ (recommended: 3.11)
- RabbitMQ
- `ffmpeg` available in `PATH` (used for silence padding; the code falls back to PCM padding if unavailable)

Install `ffmpeg` on Ubuntu/Debian:

```bash
sudo apt update
sudo apt install -y ffmpeg
```

## Local Setup

```bash
python3 -m venv .venv
source .venv/bin/activate
pip install --upgrade pip
pip install -r requirements.txt
```

The first run may download model assets (Piper/Kokoro/MMS), so internet access is required.

## Environment Variables

Create a `.env` file in the project root:

```env
# RabbitMQ
RABBITMQ_HOST=localhost
RABBITMQ_PORT=5672
RABBITMQ_USER=guest
RABBITMQ_PASS=guest

# Queue / Exchange
TTS_REQUEST_EXCHANGE=AI_TTS_PIPER_EXCHANGE_INPUT
TTS_QUEUE_REQUEST=AI_TTS_PIPER_QUEUE_IN
TTS_RESULT_EXCHANGE=AI_TTS_PIPER_EXCHANGE_RESULT
TTS_RESULT_QUEUE=AI_TTS_PIPER_QUEUE_OUT
TTS_WORKFLOW_SINGLE=process_tts_piper

# Runtime
LOG_LEVEL=INFO
TTS_OUTPUT_SAMPLE_RATE=22050
```

Other variables use defaults from code if not set.

## Run Locally

```bash
source .venv/bin/activate
python worker.py
```

When started successfully, the worker will connect to RabbitMQ, bind exchanges/queues, preload model pipelines, and wait for messages.

## Docker

### 1) Build image

```bash
docker build -t piper-tts-worker:latest .
```

### 2) Run worker container

```bash
docker run --rm \
  --name piper-tts-worker \
  --env-file .env \
  -e RABBITMQ_HOST=host.docker.internal \
  -v "$(pwd)/piper_voices:/app/piper_voices" \
  piper-tts-worker:latest
```

Notes:

- On Linux, if `host.docker.internal` is not available, use your host IP or run with host networking.
- `piper_voices` is mounted for model cache persistence.

## Docker Compose (Worker only, external RabbitMQ)

Use this when RabbitMQ is already running outside Compose:

```bash
docker compose up --build -d
```

The worker reads RabbitMQ connection settings from `.env` (`RABBITMQ_HOST`, `RABBITMQ_PORT`, `RABBITMQ_USER`, `RABBITMQ_PASS`).
If RabbitMQ is on your host machine, set `RABBITMQ_HOST=host.docker.internal`.

## Request / Result Format

### Request example

Publish JSON to `TTS_REQUEST_EXCHANGE` with header `type=process_tts_piper`:

```json
{
  "request_id": "tts-001",
  "lang": "vi",
  "text": "Xin chao, day la ban thu nghiem."
}
```

`language` can also be used instead of `lang`.

### Result fields

The worker publishes to `TTS_RESULT_EXCHANGE` (header `type=process_tts_piper`) with keys such as:

- `status`: `success` or `error`
- `audio_base64`: WAV payload (optionally gzip-compressed based on config)
- `audio_format`: `wav`
- `sample_rate`
- `time_taken`

## Operational Notes

- `worker.py` currently writes a debug file `audio.wav` after each request.
- Piper voice selection uses `piper_voice_map.json` and falls back to default voice when no language mapping exists.
- `torch` and `transformers` are heavy dependencies; plan memory accordingly (GPU optional but recommended for performance).
# moni-voice
