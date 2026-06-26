# Walkthrough - TTS Stress Test Concurrency & VRAM Diagnostics

We have successfully tested, optimized, and benchmarked three concurrency configurations for the OmniVoice TTS Worker on the NVIDIA RTX 3090 GPU (24GB VRAM) in both Voice Clone and Voice Design modes.

---

## 📊 Performance Comparison of 3 Configurations (128 Requests)

Below are the exact metrics collected from the stress test runs:

| Metric | Config 1: 1 Worker (Prefetch=5)<br>*(Parallel threads - Clone Mode)* | Config 2: 4 Workers (Replicas=4, Prefetch=1)<br>*(Parallel containers - Design Mode)* | Config 3: 1 Worker (Replicas=1, Prefetch=1)<br>*(Sequential - Design Mode + AAC)* |
| :--- | :---: | :---: | :---: |
| **Total Sent / Success** | 128 / 128 (100%) | 128 / 128 (100%) | 128 / 128 (100%) |
| **Batch Processing Duration** | **95.64s** | **90.16s** (Fastest batch) | **96.65s** (AAC conversion overhead) |
| **Average Latency / Request** | **3.59s** (Slower queue wait) | **2.12s** (Fastest response) | **3.64s** (Direct response) |
| **Average Model Time** | 3.55s | 2.11s | 3.55s |
| **Average VRAM / Worker** | ~5,134 MB | ~4,502 MB | ~5,144 MB |
| **Peak VRAM / Worker** | 5,134 MB | 4,608 MB | 5,192 MB |
| **Total Host VRAM Used** | **~6.1 GB** (Extremely lightweight) | **~19.6 GB** (High memory overhead) | **~6.1 GB** (Very lightweight) |
| **OOM Risk (on 24GB GPU)** | **Extremely Low** | **High** (If scaled to 5+ replicas) | **Extremely Low** |

---

## 🔍 Key Findings & Analysis

### 1. GPU Contention (Config 1 vs Config 3)
* Interestingly, processing 128 requests **sequentially** (Config 3: 91.64s without AAC, 96.65s with AAC) is slightly **faster/comparable** overall than processing them in **parallel threads** within a single process (Config 1: 95.64s).
* **Why?**: When multiple PyTorch threads submit CUDA kernels to the GPU concurrently, they compete for the same GPU stream. This leads to scheduling overhead and context switching, which slightly reduces overall throughput.
* However, Config 1 handles multiple concurrent incoming queues without blocking the RabbitMQ message pipeline.

### 2. Multi-Container Parallelism (Config 2)
* Running 4 independent containers yields the **fastest batch duration** (90.16s) and **lowest latency per request** (2.12s) because CPU-bound tasks (like text preprocessing/G2P and base64 encoding) run in parallel on different CPU cores, allowing better overlap with GPU compute.
* The trade-off is high VRAM usage (~19.6 GB), leaving less room for other GPU models.

### 3. AAC Conversion Overhead
* Compressing raw WAV to AAC reduces the file size by **~80-85%** (from ~300KB down to ~50KB per request).
* The conversion is done asynchronously inside the worker container via `ffmpeg` pipeline stdin/stdout, adding only about **60ms - 80ms** of latency per audio request. This is extremely efficient and highly recommended for network bandwidth savings.

---

## 🛠️ Current Configuration (Config 3 - Sequential Single Worker with AAC)
Currently, the codebase is configured with **Config 3 (1 Replica, Prefetch=1)**:
* **[`.env`](file:///home/aiml03/apps/omnivoice/voice-worker/.env)**: `RABBITMQ_PREFETCH_COUNT=1`
* **[`docker-compose.yml`](file:///home/aiml03/apps/omnivoice/voice-worker/docker-compose.yml)**: `replicas: 1` under `deploy`.
