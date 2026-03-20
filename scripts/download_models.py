"""
Download model weights for EchoMimicV3, LivePortrait, and MuseTalk.
Run this script before deploying to GPU:
  $ python scripts/download_models.py
"""
import os
import subprocess
import sys
from pathlib import Path
from loguru import logger


MODELS_DIR = Path(os.environ.get("MODELS_DIR", "./models"))

# LivePortrait model weights (from official HuggingFace)
LIVEPORTRAIT_MODELS = {
    "appearance_feature_extractor.pth": "https://huggingface.co/KwaiVGI/LivePortrait/resolve/main/liveportrait/base_models/appearance_feature_extractor.pth",
    "motion_extractor.pth": "https://huggingface.co/KwaiVGI/LivePortrait/resolve/main/liveportrait/base_models/motion_extractor.pth",
    "warping_module.pth": "https://huggingface.co/KwaiVGI/LivePortrait/resolve/main/liveportrait/base_models/warping_module.pth",
    "spade_generator.pth": "https://huggingface.co/KwaiVGI/LivePortrait/resolve/main/liveportrait/base_models/spade_generator.pth",
    "stitching_retargeting.pth": "https://huggingface.co/KwaiVGI/LivePortrait/resolve/main/liveportrait/retargeting_models/stitching_retargeting_module.pth",
}


def download_file(url: str, output_path: str):
    """Download a file from URL using wget or curl."""
    if os.path.exists(output_path):
        size = os.path.getsize(output_path)
        if size > 1000:
            logger.info(f"  Already exists: {output_path} ({size:,} bytes)")
            return
        else:
            logger.warning(f"  Removing corrupt file ({size} bytes): {output_path}")
            os.remove(output_path)

    logger.info(f"  Downloading: {os.path.basename(output_path)}")
    logger.info(f"  From: {url}")

    try:
        subprocess.run(
            ["wget", "-q", "--show-progress", "-O", output_path, url],
            check=True,
        )
    except (subprocess.CalledProcessError, FileNotFoundError):
        try:
            subprocess.run(
                ["curl", "-L", "-o", output_path, url],
                check=True,
            )
        except subprocess.CalledProcessError as e:
            logger.error(f"  Download failed: {e}")
            raise


def download_hf_model(repo_id: str, local_dir: str, allow_patterns=None, required_files=None):
    """Download a HuggingFace model/repo to a local directory.

    Checks for meaningful model files (not just metadata like .gitattributes).
    If required_files is provided, also verifies those specific files exist.
    """
    if os.path.exists(local_dir):
        # Check for actual model files, not just HF metadata
        meaningful = [
            f for f in Path(local_dir).rglob("*")
            if f.is_file()
            and f.stat().st_size > 1000
            and f.name not in {".gitattributes", "README.md"}
        ]
        if meaningful:
            # If specific required files are given, verify they all exist
            if required_files:
                missing = [rf for rf in required_files if not os.path.exists(os.path.join(local_dir, rf))]
                if missing:
                    logger.warning(f"  Incomplete download: missing {missing}, re-downloading...")
                else:
                    logger.info(f"  Already exists: {local_dir} ({len(meaningful)} model files)")
                    return
            else:
                logger.info(f"  Already exists: {local_dir} ({len(meaningful)} model files)")
                return

    logger.info(f"  Downloading HF repo: {repo_id} → {local_dir}")

    try:
        from huggingface_hub import snapshot_download
        snapshot_download(
            repo_id=repo_id,
            local_dir=local_dir,
            allow_patterns=allow_patterns,
        )
    except ImportError:
        logger.error("huggingface_hub not installed. Run: pip install huggingface_hub")
        raise
    except Exception as e:
        logger.error(f"  HF download failed: {e}")
        raise


def download_musetalk_models(mt_dir: Path):
    """Download all MuseTalk v1.5 model weights."""

    # 1. MuseTalk UNet v1.5 (~3.4 GB)
    # HF repo structure: musetalkV15/musetalk.json, musetalkV15/unet.pth
    # Download into mt_dir so files land at mt_dir/musetalkV15/
    unet_dir = mt_dir / "musetalkV15"
    unet_dir.mkdir(parents=True, exist_ok=True)
    if not (unet_dir / "unet.pth").exists():
        logger.info("  Downloading MuseTalk v1.5 UNet from TMElyralab/MuseTalk...")
        download_hf_model(
            repo_id="TMElyralab/MuseTalk",
            local_dir=str(mt_dir),
            allow_patterns=["musetalkV15/*"],
        )
    else:
        logger.info(f"  Already exists: {unet_dir / 'unet.pth'}")

    # 2. SD VAE (sd-vae-ft-mse, ~335 MB)
    vae_dir = mt_dir / "sd-vae-ft-mse"
    vae_dir.mkdir(parents=True, exist_ok=True)
    download_hf_model(
        repo_id="stabilityai/sd-vae-ft-mse",
        local_dir=str(vae_dir),
        allow_patterns=[
            "config.json",
            "diffusion_pytorch_model.safetensors",
            "diffusion_pytorch_model.bin",
        ],
    )

    # 3. Whisper-tiny (~39 MB)
    whisper_dir = mt_dir / "whisper"
    whisper_dir.mkdir(parents=True, exist_ok=True)
    download_hf_model(
        repo_id="openai/whisper-tiny",
        local_dir=str(whisper_dir),
    )

    # 4. Face parsing BiSeNet (~98 MB total)
    fp_dir = mt_dir / "face-parse-bisent"
    fp_dir.mkdir(parents=True, exist_ok=True)

    # BiSeNet trained weights (from vivym/face-parsing-bisenet on HuggingFace)
    download_file(
        url="https://huggingface.co/vivym/face-parsing-bisenet/resolve/main/79999_iter.pth",
        output_path=str(fp_dir / "79999_iter.pth"),
    )

    # ResNet-18 pretrained backbone (from PyTorch official CDN)
    download_file(
        url="https://download.pytorch.org/models/resnet18-5c106cde.pth",
        output_path=str(fp_dir / "resnet18-5c106cde.pth"),
    )


def download_echomimic_models(em_dir: Path):
    """Download EchoMimicV3 Flash Pro model weights (~23 GB total)."""

    # 1. Wan2.1-Fun-V1.1-1.3B-InP backbone (~19 GB)
    logger.info("  Downloading Wan2.1-Fun backbone (transformer, VAE, text/image encoders)...")
    download_hf_model(
        "alibaba-pai/Wan2.1-Fun-V1.1-1.3B-InP",
        str(em_dir / "Wan2.1-Fun-V1.1-1.3B-InP"),
        required_files=[
            "config.json",
            "diffusion_pytorch_model.safetensors",
            "Wan2.1_VAE.pth",
        ],
    )

    # 2. EchoMimicV3 Flash Pro weights (~3.73 GB)
    logger.info("  Downloading EchoMimicV3 Flash Pro weights...")
    download_hf_model(
        "BadToBest/EchoMimicV3",
        str(em_dir / "EchoMimicV3"),
        allow_patterns=["echomimicv3-flash-pro/*"],
    )

    # 3. chinese-wav2vec2-base audio encoder (~360 MB)
    logger.info("  Downloading chinese-wav2vec2-base audio encoder...")
    download_hf_model(
        "TencentGameMate/chinese-wav2vec2-base",
        str(em_dir / "chinese-wav2vec2-base"),
    )


def download_birefnet_model():
    """Download BiRefNet background removal model (~973 MB from HuggingFace)."""
    br_dir = MODELS_DIR / "birefnet"
    br_dir.mkdir(parents=True, exist_ok=True)
    download_hf_model(
        repo_id="ZhengPeng7/BiRefNet",
        local_dir=str(br_dir),
    )


def download_gfpgan_model(models_dir: Path):
    """Download GFPGAN face enhancement + Real-ESRGAN x2plus background upscaler."""
    gfpgan_dir = models_dir / "realesrgan"
    gfpgan_dir.mkdir(parents=True, exist_ok=True)

    # GFPGAN v1.4 face restoration (~348 MB)
    download_file(
        url="https://github.com/TencentARC/GFPGAN/releases/download/v1.3.4/GFPGANv1.4.pth",
        output_path=str(gfpgan_dir / "GFPGANv1.4.pth"),
    )

    # Real-ESRGAN x2plus background upscaler (~67 MB)
    download_file(
        url="https://github.com/xinntao/Real-ESRGAN/releases/download/v0.2.1/RealESRGAN_x2plus.pth",
        output_path=str(gfpgan_dir / "RealESRGAN_x2plus.pth"),
    )


def main():
    logger.info("=" * 60)
    logger.info("nosi - Model Downloader")
    logger.info("=" * 60)

    # Create directories
    em_dir = MODELS_DIR / "echomimic"
    lp_dir = MODELS_DIR / "liveportrait"
    mt_dir = MODELS_DIR / "musetalk"
    em_dir.mkdir(parents=True, exist_ok=True)
    lp_dir.mkdir(parents=True, exist_ok=True)
    mt_dir.mkdir(parents=True, exist_ok=True)

    # Download EchoMimicV3 models (primary pipeline)
    logger.info("\n[1/5] Downloading EchoMimicV3 Flash Pro models...")
    download_echomimic_models(em_dir)

    # Download LivePortrait models (fallback)
    logger.info("\n[2/5] Downloading LivePortrait models...")
    for filename, url in LIVEPORTRAIT_MODELS.items():
        download_file(url, str(lp_dir / filename))

    # Download MuseTalk models (fallback: VAE, UNet, Whisper, face parsing)
    logger.info("\n[3/5] Downloading MuseTalk v1.5 models...")
    download_musetalk_models(mt_dir)

    # Download BiRefNet (background removal — replaces rembg)
    logger.info("\n[4/5] Downloading BiRefNet background removal model...")
    download_birefnet_model()

    # Download GFPGAN + Real-ESRGAN (face enhancement + 2x upscaling)
    logger.info("\n[5/5] Downloading GFPGAN + Real-ESRGAN models...")
    download_gfpgan_model(MODELS_DIR)

    logger.info("\n" + "=" * 60)
    logger.info("All models downloaded successfully!")
    logger.info(f"Models directory: {MODELS_DIR.absolute()}")
    logger.info("=" * 60)


if __name__ == "__main__":
    main()
