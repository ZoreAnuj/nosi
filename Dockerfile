# ==============================================================================
# nosi - AI Avatar GPU Worker
# Base: RunPod PyTorch image (CUDA 12.8.1, PyTorch 2.8.0, Ubuntu 24.04)
#
# Pip installs are split into separate layers so no single layer exceeds
# GHCR's 10 GB limit, avoiding 400 Bad Request errors during docker push.
# ==============================================================================

FROM runpod/pytorch:1.0.2-cu1281-torch280-ubuntu2404

ENV DEBIAN_FRONTEND=noninteractive
ENV PYTHONUNBUFFERED=1
ENV PYTHONDONTWRITEBYTECODE=1
# Persist torch.compile kernel cache on a persistent volume
# so AUTOTUNE benchmarking (~2-5 min) only runs once, not every pod restart
ENV TORCHINDUCTOR_CACHE_DIR=/workspace/.torch_cache

# System dependencies
RUN (apt-get update || true) && apt-get install -y --no-install-recommends \
    ffmpeg libsm6 libxext6 libgl1 \
    libglib2.0-0 libxrender1 \
    curl poppler-utils \
    && rm -rf /var/lib/apt/lists/*

WORKDIR /app

RUN pip install --no-cache-dir --upgrade pip

# Note: Do NOT install TensorRT — it registers a buggy execution provider
# that crashes onnxruntime-gpu on CUDA 12.8. CUDAExecutionProvider is sufficient.
# Note: torch/torchvision/torchaudio are already in the base image.

# ── Layer 1: numpy (pinned first — many deps below require 1.x) ───────────────
RUN pip install --no-cache-dir \
    numpy==1.26.4

# ── Layer 2: Core ML vision (~2–3 GB) ────────────────────────────────────────
RUN pip install --no-cache-dir \
    onnxruntime-gpu>=1.19.2 \
    opencv-python-headless==4.10.0.84 \
    Pillow==10.4.0 \
    scipy==1.14.1 \
    scikit-image==0.24.0 \
    mediapipe==0.10.14 \
    insightface==0.7.3 \
    imageio==2.35.1 \
    imageio-ffmpeg==0.5.1 \
    ffmpeg-python==0.2.0 \
    kornia>=0.7.0 \
    timm>=0.9.0

# ── Layer 3: Face enhancement — GFPGAN + Real-ESRGAN (~1–2 GB) ───────────────
# --no-build-isolation reuses the base-image torch instead of re-downloading
# it (~6–8 GB) into pip's isolated PEP-517 build environment.
RUN pip install --no-cache-dir --no-build-isolation \
    basicsr>=1.4.2 \
    gfpgan>=1.3.8 \
    realesrgan>=0.3.0

# ── Layer 4: Transformers / Diffusers ecosystem (~3–4 GB) ─────────────────────
RUN pip install --no-cache-dir \
    diffusers>=0.30.2 \
    transformers>=4.39.2 \
    accelerate>=0.28.0 \
    huggingface_hub>=0.23.0 \
    safetensors>=0.4.0 \
    omegaconf \
    einops>=0.8.1 \
    sentencepiece>=0.2.0 \
    pyloudnorm>=0.1.0

# ── Layer 5: Audio (~500 MB) ──────────────────────────────────────────────────
RUN pip install --no-cache-dir \
    librosa==0.10.2 \
    soundfile==0.12.1 \
    pydub==0.25.1 \
    faster-whisper==1.1.0

# ── Layer 6: OCR + cloud storage (~500 MB–1 GB) ──────────────────────────────
RUN pip install --no-cache-dir \
    easyocr==1.7.2 \
    pdf2image==1.17.0 \
    boto3==1.35.19 \
    httpx==0.27.2 \
    aiofiles==24.1.0 \
    aiohttp==3.10.5

# ── Layer 7: FastAPI + utils (small) ─────────────────────────────────────────
RUN pip install --no-cache-dir \
    fastapi==0.115.0 \
    "uvicorn[standard]==0.30.6" \
    python-multipart==0.0.9 \
    websockets==12.0 \
    "pydantic>=2.9.2" \
    "pydantic-settings>=2.5.2" \
    python-dotenv==1.0.1 \
    loguru==0.7.2 \
    redis==5.0.8 \
    celery==5.4.0

# Create required directories
RUN mkdir -p /app/models/liveportrait /app/models/musetalk /app/models/easyocr \
    /app/tmp /app/output /app/output/audio

# Copy application code
COPY app/ ./app/
COPY config/ ./config/
COPY scripts/ ./scripts/

# Download model weights during build (production only)
ARG DOWNLOAD_MODELS=false
RUN if [ "$DOWNLOAD_MODELS" = "true" ]; then python scripts/download_models.py; fi

EXPOSE 8000

HEALTHCHECK --interval=30s --timeout=10s --retries=3 --start-period=60s \
    CMD curl -f http://localhost:8000/health || exit 1

CMD ["uvicorn", "app.main:app", "--host", "0.0.0.0", "--port", "8000", "--workers", "1", "--timeout-keep-alive", "120"]
