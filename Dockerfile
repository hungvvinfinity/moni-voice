FROM nvidia/cuda:12.8.0-runtime-ubuntu22.04

ENV PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1 \
    PIP_NO_CACHE_DIR=1 \
    VIRTUAL_ENV=/opt/venv \
    PATH="/opt/venv/bin:$PATH" \
    LD_LIBRARY_PATH="/opt/venv/lib/python3.10/site-packages/nvidia/cublas/lib:/opt/venv/lib/python3.10/site-packages/nvidia/cudnn/lib:/opt/venv/lib/python3.10/site-packages/nvidia/cuda_runtime/lib:/opt/venv/lib/python3.10/site-packages/torch/lib:${LD_LIBRARY_PATH}"

WORKDIR /app

RUN apt-get update \
    && apt-get install -y --no-install-recommends \
        python3 \
        python3-pip \
        python3-venv \
        python3-dev \
        cython3 \
        ffmpeg \
        build-essential \
        cmake \
        pkg-config \
    && rm -rf /var/lib/apt/lists/*

COPY requirements.txt /app/requirements.txt
RUN python3 -m venv /opt/venv \
    && /opt/venv/bin/python -m pip install --upgrade pip \
    && /opt/venv/bin/python -m pip install -r /app/requirements.txt \
    && /opt/venv/bin/python -m pip uninstall -y torch torchvision torchaudio \
    && /opt/venv/bin/python -m pip install --no-cache-dir --force-reinstall --index-url https://download.pytorch.org/whl/cu128 torch torchvision torchaudio \
    && /opt/venv/bin/python -m pip uninstall -y onnxruntime onnxruntime-gpu \
    && /opt/venv/bin/python -m pip install --no-cache-dir onnxruntime-gpu \
    && /opt/venv/bin/python -m unidic download

COPY . /app

CMD ["python3", "worker.py"]
