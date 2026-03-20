"""
MuseTalk v1.5 neural lip-sync library.
Vendored from official MuseTalk with minimal modifications:
- Configurable model paths (no hardcoded paths)
- MediaPipe face detection replacing DWPose/mmpose
- numpy array audio input support
"""
from .vae import VAE
from .unet import UNet, PositionalEncoding
from .audio_processor import AudioProcessor
from .face_parsing import FaceParsing
from .preprocessing import FacePreprocessor
from .blending import get_image_blending, get_image_prepare_material

__all__ = [
    "VAE",
    "UNet",
    "PositionalEncoding",
    "AudioProcessor",
    "FaceParsing",
    "FacePreprocessor",
    "get_image_blending",
    "get_image_prepare_material",
]
