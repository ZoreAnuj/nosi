from pydantic_settings import BaseSettings
from typing import Optional


class Settings(BaseSettings):
    # Server
    host: str = "0.0.0.0"
    port: int = 8000
    debug: bool = False
    workers: int = 1

    # Redis
    redis_url: str = "redis://localhost:6379"

    # Model Paths
    echomimic_model_path: str = "./models/echomimic"
    liveportrait_model_path: str = "./models/liveportrait"
    musetalk_model_path: str = "./models/musetalk"
    musetalk_version: str = "v15"
    whisper_model_size: str = "base"

    # BiRefNet (background removal)
    birefnet_model_id: str = "ZhengPeng7/BiRefNet"
    birefnet_resolution: int = 1024

    # GFPGAN face enhancement + Real-ESRGAN upscaling
    gfpgan_model_path: str = "./models/realesrgan/GFPGANv1.4.pth"
    realesrgan_model_path: str = "./models/realesrgan/RealESRGAN_x2plus.pth"

    # Pipeline priority
    load_echomimic: bool = False

    # torch.compile optimization
    torch_compile_enabled: bool = True
    torch_compile_mode: str = "max-autotune"

    # Batch sizes
    realesrgan_batch_size: int = 8
    lp_render_batch_size: int = 256
    musetalk_batch_size: int = 512
    hls_parallel_encodes: int = 4

    # Output resolution
    output_max_dim: int = 1920
    render_max_dim: int = 960
    output_upscale_factor: int = 1
    skip_neural_upscale: bool = True
    avatar_scale_boost: float = 1.0

    # GPU
    cuda_visible_devices: str = "0"
    torch_dtype: str = "float16"

    # Output
    temp_dir: str = "./tmp"
    output_dir: str = "./output"

    # Avatar Cache
    avatar_cache_dir: str = "./cache/avatars"

    class Config:
        env_file = ".env"
        env_file_encoding = "utf-8"


settings = Settings()
