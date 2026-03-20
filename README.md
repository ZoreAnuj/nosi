# Nosi - Real-Time AI Avatar Toolkit

Open-source toolkit for real-time AI avatar generation with lip synchronization, face animation, and video composition. Implements three lip-sync backends (EchoMimic, LivePortrait, MuseTalk) with GPU-accelerated inference on RunPod.

## Architecture

- **Lip Sync Engines** (`app/services/lipsync/`)
  - EchoMimic - Diffusion-based audio-driven face animation using Wav2Vec2 embeddings and a custom transformer pipeline
  - LivePortrait - Appearance feature extraction + motion transfer with dense motion estimation and SPADE generation
  - MuseTalk - VAE-based lip region inpainting with face parsing (BiSeNet) and audio-conditioned latent prediction
- **Video Composer** (`app/services/lipsync/video_composer.py`) - Merges lip-synced face regions back into full-frame video with GFPGAN face enhancement
- **Transcription** (`app/services/transcription/`) - Faster-Whisper ASR for audio-to-text alignment
- **OCR** (`app/services/ocr/`) - GPU-accelerated EasyOCR for text extraction from video frames
- **Job Queue** (`app/services/queue/`) - Redis + Celery async task processing for batch video generation

## Stack

Python / PyTorch / CUDA / FastAPI / Redis / Celery / ONNX Runtime / RunPod GPU

## Deployment

```bash
docker build -t nosi . && docker run --gpus all -p 8000:8000 nosi
```

Pre-built for RunPod PyTorch image (CUDA 12.8, PyTorch 2.8.0, Ubuntu 24.04).
