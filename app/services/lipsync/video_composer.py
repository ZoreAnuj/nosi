"""
Video Composer - Combines animated frames with audio into final video.

Primary path: LivePortrait + MuseTalk (head-only, neural render + lip sync)
Secondary path: EchoMimicV3 Flash Pro (full body, 8-step diffusion)
"""
import os
import uuid
import tempfile
import asyncio
import time
import numpy as np
import cv2
from pathlib import Path
from typing import List, Optional, Callable, Awaitable, Tuple
from loguru import logger

try:
    import imageio
    IMAGEIO_AVAILABLE = True
except ImportError:
    IMAGEIO_AVAILABLE = False

from .liveportrait_service import LivePortraitService
from .musetalk_service import MuseTalkService


class VideoComposer:
    """
    Orchestrates the full video generation pipeline.

    Primary path (LivePortrait + MuseTalk):
      1. LivePortrait: Face detection, appearance extraction, head motion
      2. MuseTalk: Audio-driven lip sync
      3. ffmpeg lanczos upscale to 4K during encode (Real-ESRGAN skippable)

    Secondary path (EchoMimicV3 Flash Pro):
      source_image + audio → EchoMimicV3 (8 diffusion steps) → full-body frames → encode
    """

    def __init__(
        self,
        liveportrait: LivePortraitService,
        musetalk: MuseTalkService,
        output_dir: str = "./output",
        temp_dir: str = "./tmp",
        avatar_cache=None,
        echomimic=None,
    ):
        self.echomimic = echomimic  # Secondary: EchoMimicV3 Flash Pro
        self.liveportrait = liveportrait
        self.musetalk = musetalk
        self.output_dir = os.path.abspath(output_dir)
        self.temp_dir = os.path.abspath(temp_dir)
        self.avatar_cache = avatar_cache
        self.fps = 25
        from config.settings import settings as _init_settings
        # Internal rendering at render_max_dim, ffmpeg upscales to output_max_dim
        render_dim = _init_settings.render_max_dim
        self.video_size = (render_dim, render_dim)
        self.output_max_dim = _init_settings.output_max_dim
        self.birefnet_model = None       # BiRefNet for background removal
        self.face_enhancer = None        # GFPGAN face enhancement (no upscaling)
        self._prev_alpha = None          # EMA state for per-frame temporal smoothing
        self._nvenc_available = None     # Cached NVENC availability (None = untested)

        os.makedirs(output_dir, exist_ok=True)
        os.makedirs(temp_dir, exist_ok=True)

    async def load_birefnet(self):
        """Load BiRefNet model for high-quality background removal.

        Native PyTorch model (no ONNX), so no CUDA init ordering constraint.
        """
        try:
            import torch
            from transformers import AutoModelForImageSegmentation

            device = "cuda" if torch.cuda.is_available() else "cpu"
            dtype = torch.float16 if device == "cuda" else torch.float32

            # Try local path first, fall back to HuggingFace hub
            from config.settings import settings
            local_path = os.path.join(settings.echomimic_model_path, "..", "birefnet")
            local_path = os.path.normpath(local_path)
            model_path = local_path if os.path.exists(local_path) else settings.birefnet_model_id

            logger.info(f"Loading BiRefNet from {model_path}...")
            self.birefnet_model = AutoModelForImageSegmentation.from_pretrained(
                model_path, trust_remote_code=True, dtype=dtype,
            ).to(device).eval()

            logger.info(f"BiRefNet loaded on {device} ({dtype})")

        except Exception as e:
            logger.error(f"Failed to load BiRefNet: {e}")
            logger.warning("Background removal will use GrabCut fallback")

    async def load_face_enhancer(self):
        """Load GFPGAN face enhancement with Real-ESRGAN 2x background upscaler.

        Uses GFPGANv1.4 for face restoration + Real-ESRGAN x2plus for background.
        Output is 2x input resolution (512x512 → 1024x1024).
        """
        try:
            import torch
            import warnings

            # Compatibility shim: basicsr uses `import torchvision.transforms.functional_tensor`
            # which was removed in torchvision 0.18+ (PyTorch 2.3+).
            import sys
            import torchvision.transforms.functional as _TF
            if "torchvision.transforms.functional_tensor" not in sys.modules:
                sys.modules["torchvision.transforms.functional_tensor"] = _TF

            # Suppress torchvision weights deprecation warnings from facexlib/basicsr.
            # These libraries pass deprecated arguments to torchvision.models internally.
            # We can't modify installed packages, so suppress the warnings.
            warnings.filterwarnings(
                "ignore",
                message=".*'weights' are deprecated since 0.13.*",
                category=UserWarning,
            )
            warnings.filterwarnings(
                "ignore",
                message=".*parameter 'pretrained' is deprecated.*",
                category=UserWarning,
            )

            from gfpgan import GFPGANer
            from config.settings import settings

            # Resolve model paths from shared models dir
            models_root = os.path.normpath(os.path.join(settings.echomimic_model_path, ".."))
            realesrgan_dir = os.path.join(models_root, "realesrgan")

            gfpgan_path = os.path.join(realesrgan_dir, "GFPGANv1.4.pth")
            if not os.path.exists(gfpgan_path):
                gfpgan_path = settings.gfpgan_model_path
            if not os.path.exists(gfpgan_path):
                logger.warning(f"GFPGAN model not found at {gfpgan_path}")
                return

            # Build Real-ESRGAN x2plus background upsampler
            bg_upsampler = None
            realesrgan_path = os.path.join(realesrgan_dir, "RealESRGAN_x2plus.pth")
            if not os.path.exists(realesrgan_path):
                realesrgan_path = settings.realesrgan_model_path
            if os.path.exists(realesrgan_path):
                try:
                    from basicsr.archs.rrdbnet_arch import RRDBNet
                    from realesrgan import RealESRGANer

                    rrdb_net = RRDBNet(num_in_ch=3, num_out_ch=3, num_feat=64, num_block=23, num_grow_ch=32, scale=2)
                    bg_upsampler = RealESRGANer(
                        scale=2,
                        model_path=realesrgan_path,
                        model=rrdb_net,
                        tile=256,
                        tile_pad=10,
                        pre_pad=0,
                        half=torch.cuda.is_available(),
                    )
                    logger.info("Real-ESRGAN x2plus background upsampler loaded")
                except Exception as e:
                    logger.warning(f"Failed to load Real-ESRGAN bg_upsampler: {e}")
                    logger.warning("GFPGAN will run without background upscaling")
            else:
                logger.warning(f"Real-ESRGAN model not found at {realesrgan_path}, no bg upscaling")

            # Store Real-ESRGAN separately for fast per-frame upscaling
            # (bypasses GFPGAN face detection overhead: ~100-200ms vs 1-6s per frame)
            self.upscaler = bg_upsampler

            # Apply torch.compile to RRDBNet for batched upscale speedup
            if bg_upsampler is not None:
                self._compile_upscaler(bg_upsampler)

            self.face_enhancer = GFPGANer(
                model_path=gfpgan_path,
                upscale=2,           # 2x resolution (512→1024)
                arch="clean",
                channel_multiplier=2,
                bg_upsampler=bg_upsampler,
            )
            logger.info(f"GFPGAN v1.4 loaded (2x upscale, bg_upsampler={'yes' if bg_upsampler else 'no'})")

        except Exception as e:
            logger.error(f"Failed to load GFPGAN: {e}")
            logger.warning("Face enhancement will be disabled")
            self.face_enhancer = None

    def _compile_upscaler(self, upsampler):
        """Apply torch.compile + channels_last to RRDBNet inside RealESRGANer.

        RRDBNet runs 1500x for a 60s video (once per frame in batched mode).
        Uses max-autotune-no-cudagraphs for Triton kernel benchmarking
        (15-25% over default) + channels_last NHWC memory format for
        NVIDIA tensor core utilization (20-80% CNN speedup).
        Warmup runs a dummy batch to trigger JIT at production batch size.
        """
        import torch
        from config.settings import settings

        if not settings.torch_compile_enabled:
            logger.info("torch.compile disabled for RRDBNet (config)")
            return
        if not torch.cuda.is_available():
            return

        compile_mode = "default"

        try:
            # channels_last (NHWC) for tensor core utilization
            upsampler.model = upsampler.model.to(memory_format=torch.channels_last)
            logger.info("Applied channels_last memory format to RRDBNet")

            logger.info(
                f"Applying torch.compile to RRDBNet "
                f"(mode={compile_mode}, dynamic=True, backend=inductor)..."
            )
            upsampler.model = torch.compile(
                upsampler.model,
                mode=compile_mode,
                dynamic=True,
                backend="inductor",
            )
            # Warmup at production batch size so autotuner benchmarks right shape
            batch_size = settings.realesrgan_batch_size
            dtype = torch.float16 if upsampler.half else torch.float32
            dummy = torch.randn(
                batch_size, 3, 64, 64,
                device=upsampler.device, dtype=dtype,
            ).to(memory_format=torch.channels_last)
            with torch.inference_mode():
                _ = upsampler.model(dummy)
            logger.info(f"torch.compile applied + warmed up for RRDBNet (batch={batch_size})")
        except Exception as e:
            logger.warning(f"torch.compile failed for RRDBNet (will run uncompiled): {e}")

    def _enhance_frames(self, frames: List[np.ndarray]) -> List[np.ndarray]:
        """Enhance frames using GFPGAN face restoration + Real-ESRGAN 2x upscaling.

        GFPGAN restores face regions, Real-ESRGAN upscales background.
        Output is 2x input resolution (e.g. 512x512 → 1024x1024).
        Falls back to no-op if GFPGAN is not loaded.
        """
        if not frames:
            return frames

        if not hasattr(self, 'face_enhancer') or self.face_enhancer is None:
            return frames

        logger.info(f"Starting GFPGAN + Real-ESRGAN enhancement on {len(frames)} frames (2x upscale)...")
        enhanced = []
        for i, frame in enumerate(frames):
            try:
                _, _, output = self.face_enhancer.enhance(
                    frame, has_aligned=False, only_center_face=True, paste_back=True,
                )
                enhanced.append(output)
            except Exception as e:
                if i == 0:
                    logger.warning(f"GFPGAN enhance failed for frame {i}: {e}, using original")
                enhanced.append(frame)

            if (i + 1) % 10 == 0 or i == 0:
                logger.info(f"GFPGAN enhanced {i + 1}/{len(frames)} frames")

        logger.info(f"Enhancement complete: {len(enhanced)} frames (GFPGAN + Real-ESRGAN 2x)")
        return enhanced

    def _upscale_frames_fast(self, frames: List[np.ndarray]) -> List[np.ndarray]:
        """Fast 2x upscale using Real-ESRGAN only (no GFPGAN face detection).

        ComfyUI-style approach: Real-ESRGAN is ~100-200ms per frame on GPU,
        while GFPGAN adds 1-6 seconds per frame for face detection + restoration.
        For video frames where LP/EchoMimicV3 already produces clean faces,
        pure upscaling is sufficient.
        """
        if not frames:
            return frames

        if not hasattr(self, 'upscaler') or self.upscaler is None:
            logger.info("Real-ESRGAN upscaler not available, returning original frames")
            return frames

        logger.info(f"Starting Real-ESRGAN 2x upscale on {len(frames)} frames (~100-200ms/frame)...")
        upscaled = []
        for i, frame in enumerate(frames):
            try:
                output, _ = self.upscaler.enhance(frame, outscale=2)
                upscaled.append(output)
            except Exception as e:
                if i == 0:
                    logger.warning(f"Real-ESRGAN upscale failed for frame {i}: {e}, using original")
                upscaled.append(frame)

            if (i + 1) % 50 == 0 or i == 0:
                logger.info(f"Real-ESRGAN upscaled {i + 1}/{len(frames)} frames")

        out_h, out_w = upscaled[0].shape[:2] if upscaled else (0, 0)
        logger.info(f"Upscale complete: {len(upscaled)} frames → {out_w}x{out_h}")
        return upscaled

    def _upscale_frames_batched(self, frames: List[np.ndarray]) -> List[np.ndarray]:
        """Batch 2x upscale using RRDBNet.forward() directly.

        Bypasses RealESRGANer.enhance() per-frame overhead by feeding batches
        of frames directly through the neural network. The underlying RRDBNet
        supports arbitrary batch sizes.

        Falls back to per-frame _upscale_frames_fast() on failure.
        """
        if not frames:
            return frames

        if not hasattr(self, 'upscaler') or self.upscaler is None:
            logger.info("Real-ESRGAN upscaler not available, returning original frames")
            return frames

        try:
            import torch
            from config.settings import settings

            batch_size = settings.realesrgan_batch_size
            model = self.upscaler.model
            device = self.upscaler.device
            use_half = self.upscaler.half

            logger.info(
                f"Starting batched Real-ESRGAN 2x upscale: "
                f"{len(frames)} frames, batch_size={batch_size}"
            )

            upscaled = []

            with torch.inference_mode():
                for batch_start in range(0, len(frames), batch_size):
                    batch_end = min(batch_start + batch_size, len(frames))
                    batch_frames = frames[batch_start:batch_end]

                    # Convert BGR uint8 [H,W,3] -> RGB float [B,3,H,W] on device
                    tensors = []
                    for frame in batch_frames:
                        rgb = frame[:, :, ::-1].copy()  # BGR -> RGB
                        t = torch.from_numpy(
                            rgb.transpose(2, 0, 1)
                        ).float() / 255.0
                        tensors.append(t)

                    batch_tensor = torch.stack(tensors).to(device)
                    if use_half:
                        batch_tensor = batch_tensor.half()
                    # Match channels_last format for compiled RRDBNet
                    batch_tensor = batch_tensor.to(memory_format=torch.channels_last)

                    # Direct RRDBNet forward (2x upscale)
                    output_tensor = model(batch_tensor)

                    # Convert back: [B,3,H*2,W*2] float -> [H,W,3] uint8 BGR
                    output_np = (
                        output_tensor.float().clamp(0, 1).cpu().numpy()
                    )
                    for j in range(output_np.shape[0]):
                        rgb_out = (
                            output_np[j].transpose(1, 2, 0) * 255.0
                        ).round().astype(np.uint8)
                        bgr_out = rgb_out[:, :, ::-1].copy()  # RGB -> BGR
                        upscaled.append(bgr_out)

                    if (batch_end % (batch_size * 8) == 0) or batch_start == 0:
                        logger.info(
                            f"Batched upscale: {batch_end}/{len(frames)} frames"
                        )

            out_h, out_w = upscaled[0].shape[:2] if upscaled else (0, 0)
            logger.info(
                f"Batched upscale complete: "
                f"{len(upscaled)} frames -> {out_w}x{out_h}"
            )
            return upscaled

        except Exception as e:
            logger.warning(
                f"Batched upscale failed: {e}, falling back to per-frame"
            )
            return self._upscale_frames_fast(frames)

    async def generate_talking_video(
        self,
        source_image: np.ndarray,
        audio_data: np.ndarray,
        audio_path: str,
        sample_rate: int = 16000,
        fps: int = 25,
        background_image_path: Optional[str] = None,
        avatar_image_url: Optional[str] = None,
    ) -> dict:
        """
        Full pipeline: Generate talking avatar video from image + audio.

        Args:
            source_image: Avatar image (BGR, any resolution)
            audio_data: Audio waveform (mono, float32)
            audio_path: Path to audio file (for muxing)
            sample_rate: Audio sample rate
            fps: Output video FPS
            background_image_path: Optional path to background image to composite behind avatar
            avatar_image_url: Avatar URL used as cache key for reusing prepared image/mask

        Returns:
            dict with video_path, duration, num_frames
        """
        self.fps = fps
        duration = len(audio_data) / sample_rate
        num_frames = int(duration * fps)

        pipeline_t0 = time.perf_counter()
        logger.info(
            f"Generating video: {duration:.1f}s, {num_frames} frames @ {fps}fps"
        )

        # Load background image if provided
        background_image = None
        if background_image_path:
            if not os.path.exists(background_image_path):
                logger.error(f"Background image NOT FOUND: {background_image_path}")
            else:
                background_image = self._load_background_image(background_image_path)

        # === PRIMARY PATH: LivePortrait + MuseTalk (head only, fast) ===
        if self.liveportrait.neural_available and self.musetalk.neural_available:
            from config.settings import settings as _settings
            # Prepare source image at output_max_dim resolution (preserving aspect ratio)
            source_prepared = self._get_or_prepare_source_image(source_image, avatar_image_url)

            # Pre-compute alpha mask from CLEAN source before animation distorts edges
            cached_alpha = None
            if background_image is not None:
                if avatar_image_url and self.avatar_cache:
                    cached_alpha = self.avatar_cache.load_alpha_mask(avatar_image_url)
                if cached_alpha is None:
                    logger.info("Pre-computing alpha mask from clean source image...")
                    _, cached_alpha = self._remove_background(source_prepared)
                    if avatar_image_url and self.avatar_cache:
                        self.avatar_cache.save_alpha_mask(avatar_image_url, cached_alpha)

            # Step 1: Extract audio features (Whisper embeddings + mel spectrograms)
            step_t = time.perf_counter()
            logger.info("Step 1: Extracting audio features...")
            mel_chunks = self.musetalk.audio_to_mel_chunks(audio_data, sample_rate, fps)
            audio_energy = np.mean(np.abs(mel_chunks), axis=(1, 2))
            logger.info(f"Step 1 done: {time.perf_counter() - step_t:.1f}s")

            # Step 2-3: LivePortrait neural + MuseTalk lip sync
            # Try cached LP features first (skip expensive F + M neural forward pass)
            source_info = None
            if avatar_image_url and self.avatar_cache:
                source_info = self.avatar_cache.load_source_info(
                    avatar_image_url, source_prepared.shape,
                )
            if source_info is None:
                logger.info("Step 2: Extracting source features (LivePortrait neural)...")
                source_info = self.liveportrait.extract_source_info(source_prepared)
                if source_info is not None and avatar_image_url and self.avatar_cache:
                    self.avatar_cache.save_source_info(avatar_image_url, source_info)
            else:
                logger.info("Step 2: Using cached LP source features (skipped neural extraction)")

            if source_info is not None:
                step_t = time.perf_counter()
                logger.info("Step 2b: Generating driving keypoints from audio...")
                driving_kps = self.liveportrait.generate_driving_keypoints(
                    audio_energy, num_frames, fps, source_info['kp_info'],
                )

                logger.info(f"Step 2c: Batched LP rendering {num_frames} frames (batch={_settings.lp_render_batch_size})...")
                rendered_faces = self.liveportrait.render_frames_batched(
                    source_info['feature_3d'],
                    source_info['kp_source'],
                    driving_kps,
                    batch_size=_settings.lp_render_batch_size,
                )
                logger.info(f"  LP batched render complete: {len(rendered_faces)} faces, pasting back...")
                lp_frames = self.liveportrait.paste_back_batched(
                    rendered_faces, source_prepared, source_info['face_data'],
                )
                logger.info(f"  LP paste_back complete: {len(lp_frames)} frames")
                logger.info(f"Step 2 done: {time.perf_counter() - step_t:.1f}s")

                step_t = time.perf_counter()
                logger.info("Step 3: Lip sync (MuseTalk on LP frames)...")
                lp_face_box = self._tight_face_box_from_landmarks(
                    source_info['face_data']['landmarks'], source_prepared.shape,
                )
                animated_frames = self.musetalk.generate_lip_frames(
                    source_prepared, mel_chunks, background_frames=lp_frames,
                    face_box=lp_face_box,
                )
            else:
                logger.warning("LP face detection failed, using MuseTalk + CV2 head motion")
                lip_frames = self.musetalk.generate_lip_frames(source_prepared, mel_chunks)
                animated_frames = await self._apply_head_motion(
                    lip_frames, audio_energy, fps,
                )
            logger.info(f"Step 3 done: {time.perf_counter() - step_t:.1f}s")

            # Step 4: Composite with background image (temporal smoothing removed —
            # driving keypoints are already smoothed with 120ms Gaussian filter,
            # double-smoothing at pixel level wastes ~55s and over-blurs output)
            step_t = time.perf_counter()
            final_frames = animated_frames
            if background_image is not None:
                logger.info(f"Step 4: Compositing {len(final_frames)} frames with background image...")
                final_frames = self._composite_with_background(
                    final_frames, background_image, cached_alpha_mask=cached_alpha,
                    avatar_image_url=avatar_image_url,
                )
                logger.info(f"Compositing complete - {len(final_frames)} final frames")
            logger.info(f"Step 4 done: {time.perf_counter() - step_t:.1f}s")

        # === SECONDARY PATH: EchoMimicV3 Flash Pro (full body) ===
        elif self.echomimic and self.echomimic.neural_available:
            # EchoMimicV3 handles its own image preprocessing internally
            logger.info("Step 1-3: Generating full-body animation (EchoMimicV3 Flash Pro)...")
            animated_frames = await self.echomimic.generate_frames(
                source_image=source_image,
                audio_path=audio_path,
                audio_data=audio_data,
                sample_rate=sample_rate,
                fps=fps,
            )

            # Step 4: Post-process (temporal smoothing)
            logger.info("Step 4: Post-processing frames...")
            final_frames = self._post_process_frames(animated_frames)

            # Step 4a: Per-frame BG removal (body moves, single mask won't work)
            per_frame_masks = None
            if background_image is not None and self.birefnet_model is not None:
                logger.info("Step 4a: Computing per-frame alpha masks (BiRefNet)...")
                self._reset_temporal_state()
                per_frame_masks = []
                for i, frame in enumerate(final_frames):
                    mask = self._remove_background_per_frame(frame, ema_alpha=0.8)
                    per_frame_masks.append(mask)
                    if i > 0 and i % 50 == 0:
                        logger.info(f"  Per-frame BG removal: {i}/{len(final_frames)}")
                self._reset_temporal_state()

            # Step 4b: Composite with background image
            if background_image is not None:
                logger.info(f"Step 4b: Compositing {len(final_frames)} frames with background image...")
                final_frames = self._composite_with_background(
                    final_frames, background_image,
                    per_frame_masks=per_frame_masks,
                )
                logger.info(f"Compositing complete - {len(final_frames)} final frames")

        # === NO PIPELINE AVAILABLE ===
        else:
            raise RuntimeError(
                "No lip-sync pipeline available. "
                "Check that LivePortrait + MuseTalk or EchoMimicV3 models loaded successfully."
            )

        # Step 5: Encode video with audio
        step_t = time.perf_counter()
        logger.info("Step 5: Encoding video...")
        video_path = await self._encode_video(final_frames, audio_path, fps)
        logger.info(f"Step 5 done: {time.perf_counter() - step_t:.1f}s — {video_path}")

        total_pipeline = time.perf_counter() - pipeline_t0
        logger.info(f"=== PIPELINE TOTAL: {total_pipeline:.1f}s for {num_frames} frames ({duration:.1f}s video) ===")

        output_h, output_w = final_frames[0].shape[:2] if final_frames else (0, 0)
        return {
            "video_path": video_path,
            "duration": duration,
            "num_frames": len(final_frames),
            "fps": fps,
            "resolution": f"{output_w}x{output_h}",
        }

    def _get_or_prepare_source_image(
        self, image: np.ndarray, avatar_image_url: Optional[str] = None
    ) -> np.ndarray:
        """Load prepared image from cache, or pre-enhance + prepare and cache it.

        Checks cached image dimensions match current render_max_dim setting.
        If resolution changed, re-prepares and updates cache.
        """
        max_dim = max(self.video_size)

        if avatar_image_url and self.avatar_cache:
            cached = self.avatar_cache.load_prepared_image(avatar_image_url)
            if cached is not None:
                # Validate cached image matches current resolution setting
                ch, cw = cached.shape[:2]
                if max(ch, cw) == max_dim or abs(max(ch, cw) - max_dim) <= 2:
                    logger.info(f"Using cached prepared source image ({cw}x{ch})")
                    return cached
                else:
                    logger.info(
                        f"Cached image resolution {cw}x{ch} doesn't match "
                        f"render_max_dim={max_dim}, re-preparing"
                    )

        # Pre-enhance ORIGINAL image with GFPGAN + Real-ESRGAN before resizing
        enhanced = self._preenhance_source_image(image)

        # Resize to output_max_dim preserving aspect ratio
        prepared = self._prepare_source_image(enhanced)

        if avatar_image_url and self.avatar_cache:
            self.avatar_cache.save_prepared_image(avatar_image_url, prepared)

        return prepared

    def _preenhance_source_image(self, image: np.ndarray) -> np.ndarray:
        """Pre-enhance source image with GFPGAN + Real-ESRGAN before animation.

        At high working resolutions (>= 1080px), the source already has enough
        detail, so pre-enhancement is skipped to save time. At low resolutions
        (e.g. 512), GFPGAN restores the face while Real-ESRGAN upscales 2x,
        producing a sharper LP input.
        """
        if not hasattr(self, 'face_enhancer') or self.face_enhancer is None:
            return image

        h, w = image.shape[:2]
        if max(h, w) >= 512:
            logger.info(f"Source image {w}x{h} >= 512px, skipping pre-enhancement")
            return image

        try:
            _, _, output = self.face_enhancer.enhance(
                image, has_aligned=False, only_center_face=True, paste_back=True,
            )
            out_h, out_w = output.shape[:2]
            logger.info(f"Pre-enhanced source image ({w}x{h} → {out_w}x{out_h}) with GFPGAN + Real-ESRGAN")
            return output
        except Exception as e:
            logger.warning(f"Source pre-enhancement failed: {e}, using original")
            return image

    def _prepare_source_image(self, image: np.ndarray) -> np.ndarray:
        """Resize source image so longest side = render_max_dim, preserving aspect ratio.

        No letterboxing — output matches the source's natural aspect ratio.
        Both dimensions are made divisible by 2 (required for H.264 yuv420p).
        ffmpeg upscales to output_max_dim during encode.
        """
        h, w = image.shape[:2]
        max_dim = max(self.video_size)  # e.g. 960 (render_max_dim)

        # Scale so longest side = max_dim
        scale = max_dim / max(h, w)
        if scale >= 1.0:
            # Source already >= max_dim, only downscale
            new_w = w
            new_h = h
        else:
            new_w = int(w * scale)
            new_h = int(h * scale)

        # Make divisible by 2 (H.264 yuv420p requirement)
        new_w = new_w - (new_w % 2)
        new_h = new_h - (new_h % 2)

        if new_w != w or new_h != h:
            resized = cv2.resize(image, (new_w, new_h), interpolation=cv2.INTER_LANCZOS4)
        else:
            resized = image

        # Apply avatar scale boost: zoom into centre to make avatar appear larger
        from config.settings import settings as _prep_settings
        boost = _prep_settings.avatar_scale_boost
        if boost > 1.0:
            rh, rw = resized.shape[:2]
            scaled = cv2.resize(
                resized,
                (int(rw * boost), int(rh * boost)),
                interpolation=cv2.INTER_LANCZOS4,
            )
            sh, sw = scaled.shape[:2]
            # Centre crop back to original dimensions
            y_off = (sh - rh) // 2
            x_off = (sw - rw) // 2
            resized = scaled[y_off:y_off + rh, x_off:x_off + rw]
            logger.info(f"Avatar scale boost {boost:.1%}: zoomed in ({rw}x{rh} → {sw}x{sh} → crop {rw}x{rh})")

        logger.info(f"Prepared source image: {w}x{h} → {new_w}x{new_h} (max_dim={max_dim})")
        return resized

    def _load_background_image(self, image_path: str) -> Optional[np.ndarray]:
        """Load background image, downscaled to render_max_dim.

        Background is resized so its longest side matches render_max_dim,
        keeping all pipeline stages (compositing, temporal smoothing, encoding)
        working at the internal render resolution. ffmpeg upscales to
        output_max_dim during encode.

        Args:
            image_path: Path to background image file

        Returns:
            Background image as BGR numpy array, or None on failure
        """
        image = cv2.imread(image_path, cv2.IMREAD_COLOR)
        if image is None:
            logger.error(f"Failed to load background image: {image_path}")
            return None

        h, w = image.shape[:2]
        render_dim = max(self.video_size)  # render_max_dim (e.g. 960)

        if max(h, w) > render_dim:
            scale = render_dim / max(h, w)
            new_w = int(w * scale) - (int(w * scale) % 2)
            new_h = int(h * scale) - (int(h * scale) % 2)
            image = cv2.resize(image, (new_w, new_h), interpolation=cv2.INTER_AREA)
            logger.info(f"Background image loaded: {w}x{h} → {new_w}x{new_h} (render_max_dim={render_dim})")
        else:
            logger.info(f"Background image loaded: {w}x{h}")
        return image

    def _remove_background(self, image: np.ndarray) -> Tuple[np.ndarray, np.ndarray]:
        """Remove background using BiRefNet (state-of-the-art segmentation).

        Returns:
            Tuple of (image_bgr, alpha_mask) where alpha_mask is uint8 0-255
        """
        try:
            import torch
            from PIL import Image
            import torchvision.transforms.functional as TF

            if self.birefnet_model is None:
                raise RuntimeError("BiRefNet not loaded — call load_birefnet() at startup")

            device = next(self.birefnet_model.parameters()).device
            dtype = next(self.birefnet_model.parameters()).dtype

            # BGR → RGB → PIL
            rgb = cv2.cvtColor(image, cv2.COLOR_BGR2RGB)
            pil_image = Image.fromarray(rgb)
            orig_w, orig_h = pil_image.size

            # Preprocess: resize to model input size, normalize
            from config.settings import settings
            input_size = settings.birefnet_resolution
            resized = pil_image.resize((input_size, input_size), Image.Resampling.BILINEAR)
            input_tensor = TF.to_tensor(resized).unsqueeze(0).to(device, dtype)
            input_tensor = TF.normalize(input_tensor, [0.485, 0.456, 0.406], [0.229, 0.224, 0.225])

            with torch.no_grad():
                preds = self.birefnet_model(input_tensor)[-1].sigmoid()

            # Resize prediction back to original size
            pred = preds[0].squeeze().cpu().numpy()
            alpha = (pred * 255).astype(np.uint8)
            alpha = cv2.resize(alpha, (orig_w, orig_h), interpolation=cv2.INTER_LINEAR)

            # Light morphological cleanup — close small holes, then erode
            # slightly to tighten the mask boundary and prevent background fringe
            kernel_close = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (7, 7))
            alpha = cv2.morphologyEx(alpha, cv2.MORPH_CLOSE, kernel_close)

            kernel_erode = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (3, 3))
            alpha = cv2.erode(alpha, kernel_erode, iterations=1)

            alpha = cv2.GaussianBlur(alpha, (5, 5), sigmaX=1.5)

            logger.info("Background removed with BiRefNet + morphological refinement")
            return image, alpha

        except Exception as e:
            logger.warning(f"BiRefNet failed: {e}, using GrabCut fallback")
            return self._remove_background_fallback(image)

    def _remove_background_per_frame(
        self, frame: np.ndarray, ema_alpha: float = 0.8,
    ) -> np.ndarray:
        """Remove background from a single frame with temporal EMA smoothing.

        Prevents mask flickering between consecutive frames by blending:
            smoothed_t = ema_alpha * raw_t + (1 - ema_alpha) * smoothed_{t-1}

        Args:
            frame: Single BGR frame
            ema_alpha: Smoothing factor (0.8 = 80% current, 20% previous)

        Returns:
            Alpha mask (uint8, 0-255) for this frame
        """
        _, raw_alpha = self._remove_background(frame)
        raw_float = raw_alpha.astype(np.float32)

        if self._prev_alpha is None:
            self._prev_alpha = raw_float
        else:
            self._prev_alpha = ema_alpha * raw_float + (1.0 - ema_alpha) * self._prev_alpha

        return np.clip(self._prev_alpha, 0, 255).astype(np.uint8)

    def _reset_temporal_state(self):
        """Reset temporal smoothing state between video generation calls."""
        self._prev_alpha = None

    def _remove_background_fallback(self, image: np.ndarray) -> Tuple[np.ndarray, np.ndarray]:
        """
        Fallback background removal using GrabCut algorithm.
        Works reasonably well for portrait images.
        """
        h, w = image.shape[:2]

        # Initialize mask
        mask = np.zeros((h, w), np.uint8)

        # Define rectangle around center (assume face is roughly centered)
        # Leave margins on sides and top/bottom
        margin_x = int(w * 0.1)
        margin_top = int(h * 0.05)
        margin_bottom = int(h * 0.1)
        rect = (margin_x, margin_top, w - 2 * margin_x, h - margin_top - margin_bottom)

        # GrabCut models
        bgd_model = np.zeros((1, 65), np.float64)
        fgd_model = np.zeros((1, 65), np.float64)

        try:
            # Run GrabCut
            cv2.grabCut(image, mask, rect, bgd_model, fgd_model, 5, cv2.GC_INIT_WITH_RECT)

            # Create binary mask (0, 2 = background, 1, 3 = foreground)
            mask2 = np.where((mask == 2) | (mask == 0), 0, 255).astype(np.uint8)

            # Clean up mask with morphological operations
            kernel = np.ones((5, 5), np.uint8)
            mask2 = cv2.morphologyEx(mask2, cv2.MORPH_CLOSE, kernel)
            mask2 = cv2.morphologyEx(mask2, cv2.MORPH_OPEN, kernel)

            # Smooth edges
            mask2 = cv2.GaussianBlur(mask2, (7, 7), 0)

            logger.info("Background removed using GrabCut fallback")
            return image, mask2

        except Exception as e:
            logger.warning(f"GrabCut failed: {e}, using simple threshold")
            # Last resort: simple edge-based detection
            gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)
            _, mask2 = cv2.threshold(gray, 250, 255, cv2.THRESH_BINARY_INV)
            return image, mask2

    def _composite_with_background(
        self,
        avatar_frames: List[np.ndarray],
        background_image: np.ndarray,
        avatar_width_ratio: float = 0.5,
        position: str = "bottom-center",
        cached_alpha_mask: Optional[np.ndarray] = None,
        per_frame_masks: Optional[List[np.ndarray]] = None,
        avatar_image_url: Optional[str] = None,
    ) -> List[np.ndarray]:
        """Composite avatar frames over a static background image with alpha blending.

        The same background image is used for every frame (no animation).

        Supports two masking modes:
        - Single cached mask (LP+MT path): one mask reused for all frames
        - Per-frame masks (EchoMimicV3 path): individual mask per frame

        Args:
            avatar_frames: List of avatar frames (with any background)
            background_image: Static background image (BGR, native resolution)
            avatar_width_ratio: Avatar width as ratio of background (default 0.5)
            position: Where to place avatar (bottom-center, bottom-left, bottom-right)
            cached_alpha_mask: Pre-computed single alpha mask (LP+MT path)
            per_frame_masks: List of per-frame alpha masks (EchoMimicV3 path)
            avatar_image_url: Avatar URL for saving new mask to cache
        """
        if not avatar_frames or background_image is None:
            return avatar_frames

        composited = []
        bg_h, bg_w = background_image.shape[:2]

        # Calculate target avatar size — avatar should fill ~1/2 of canvas
        first_avatar = avatar_frames[0]
        avatar_h, avatar_w = first_avatar.shape[:2]
        aspect_ratio = avatar_h / avatar_w

        # Start from width ratio, then enforce height >= 50% of canvas
        target_avatar_w = int(bg_w * avatar_width_ratio)
        target_avatar_h = int(target_avatar_w * aspect_ratio)

        # Ensure avatar is at least 80% of the canvas height
        min_avatar_h = int(bg_h * 0.8)
        if target_avatar_h < min_avatar_h:
            target_avatar_h = min_avatar_h
            target_avatar_w = int(target_avatar_h / aspect_ratio)

        # Cap at 95% of canvas height to leave a small border
        max_avatar_h = int(bg_h * 0.95)
        if target_avatar_h > max_avatar_h:
            target_avatar_h = max_avatar_h
            target_avatar_w = int(target_avatar_h / aspect_ratio)

        logger.info(f"Avatar compositing: {avatar_w}x{avatar_h} -> {target_avatar_w}x{target_avatar_h} on {bg_w}x{bg_h} background")

        # Calculate position
        if position == "bottom-center":
            x_offset = (bg_w - target_avatar_w) // 2
            y_offset = bg_h - target_avatar_h
        elif position == "bottom-left":
            x_offset = int(bg_w * 0.05)
            y_offset = bg_h - target_avatar_h
        elif position == "bottom-right":
            x_offset = bg_w - target_avatar_w - int(bg_w * 0.05)
            y_offset = bg_h - target_avatar_h
        else:
            x_offset = (bg_w - target_avatar_w) // 2
            y_offset = bg_h - target_avatar_h

        # Pre-extract the background ROI once (same for every frame)
        bg_roi = background_image[y_offset:y_offset + target_avatar_h, x_offset:x_offset + target_avatar_w].astype(np.float32)

        # Single mask mode: precompute once for all frames
        use_per_frame = per_frame_masks is not None and len(per_frame_masks) == len(avatar_frames)
        if not use_per_frame:
            if cached_alpha_mask is not None:
                logger.info("Using cached single alpha mask")
                base_alpha = cached_alpha_mask
            else:
                logger.info("Computing alpha mask (first time for this avatar)...")
                _, base_alpha = self._remove_background(first_avatar)
                if avatar_image_url and self.avatar_cache:
                    self.avatar_cache.save_alpha_mask(avatar_image_url, base_alpha)

            base_alpha_resized = cv2.resize(base_alpha, (target_avatar_w, target_avatar_h),
                                             interpolation=cv2.INTER_LINEAR)
            alpha_float = base_alpha_resized.astype(np.float32) / 255.0
            alpha_3ch = np.stack([alpha_float] * 3, axis=-1)
            inv_alpha_3ch = 1.0 - alpha_3ch

        # GPU-accelerated compositing (single-mask path: batch resize + blend)
        if not use_per_frame:
            try:
                import torch
                import torch.nn.functional as F
                if torch.cuda.is_available():
                    device = torch.device('cuda')
                    n = len(avatar_frames)
                    gpu_batch = 64
                    # Alpha mask on GPU [1, 1, target_h, target_w] — broadcast over 3 channels
                    alpha_t = torch.from_numpy(alpha_float).to(device).unsqueeze(0).unsqueeze(0)
                    inv_alpha_t = 1.0 - alpha_t
                    # Background ROI on GPU [1, 3, target_h, target_w]
                    bg_roi_np = background_image[y_offset:y_offset + target_avatar_h,
                                                  x_offset:x_offset + target_avatar_w]
                    bg_roi_gpu = torch.from_numpy(
                        bg_roi_np.transpose(2, 0, 1)
                    ).float().unsqueeze(0).to(device)
                    # Pre-blended background ROI (constant across frames)
                    bg_blended = (bg_roi_gpu * inv_alpha_t).byte()

                    # Pre-allocate ALL result frames at once (single memcpy)
                    all_results = np.tile(background_image, (n, 1, 1, 1))

                    with torch.inference_mode():
                        for bs in range(0, n, gpu_batch):
                            be = min(bs + gpu_batch, n)
                            batch = avatar_frames[bs:be]
                            cur_bs = be - bs
                            # Stack batch directly from numpy
                            batch_np = np.stack([f.transpose(2, 0, 1) for f in batch])
                            batch_gpu = torch.from_numpy(batch_np).float().to(device)
                            resized = F.interpolate(
                                batch_gpu,
                                size=(target_avatar_h, target_avatar_w),
                                mode='bilinear', align_corners=False,
                            )
                            blended_gpu = (
                                resized * alpha_t + bg_blended
                            ).clamp(0, 255).byte().cpu().numpy()
                            # Write ROI directly into pre-allocated array
                            for j in range(cur_bs):
                                all_results[bs + j, y_offset:y_offset + target_avatar_h,
                                            x_offset:x_offset + target_avatar_w] = blended_gpu[j].transpose(1, 2, 0)
                            if bs > 0 and bs % (gpu_batch * 4) == 0:
                                logger.info(f"GPU compositing: {be}/{n}")

                    logger.info(f"GPU composited {n} frames")
                    return list(all_results)
            except Exception as e:
                logger.warning(f"GPU compositing failed ({e}), using CPU")
                composited = []

        # CPU fallback (per-frame resize + blend)
        for i, avatar in enumerate(avatar_frames):
            avatar_resized = cv2.resize(avatar, (target_avatar_w, target_avatar_h),
                                        interpolation=cv2.INTER_AREA)

            # Per-frame mask: recompute alpha_3ch for each frame
            if use_per_frame:
                frame_alpha = cv2.resize(per_frame_masks[i], (target_avatar_w, target_avatar_h),
                                         interpolation=cv2.INTER_LINEAR)
                af = frame_alpha.astype(np.float32) / 255.0
                alpha_3ch = np.stack([af] * 3, axis=-1)
                inv_alpha_3ch = 1.0 - alpha_3ch

            result = background_image.copy()
            avatar_float = avatar_resized.astype(np.float32)
            blended = np.clip(avatar_float * alpha_3ch + bg_roi * inv_alpha_3ch, 0, 255).astype(np.uint8)
            result[y_offset:y_offset + target_avatar_h, x_offset:x_offset + target_avatar_w] = blended
            composited.append(result)

            if i > 0 and i % 100 == 0:
                logger.info(f"Composited {i}/{len(avatar_frames)} frames")

        logger.info(f"Compositing complete: {len(composited)} frames")
        return composited

    async def _apply_head_motion(
        self,
        lip_frames: List[np.ndarray],
        audio_energy: np.ndarray,
        fps: int,
    ) -> List[np.ndarray]:
        """
        Apply subtle head motion from LivePortrait on top of lip-synced frames.
        This adds natural head movement, eye blinks, and breathing.
        """
        num_frames = len(lip_frames)
        animated = []

        # Generate motion sequence
        motion_seq = self.liveportrait.generate_motion_sequence(
            audio_energy, num_frames, fps
        )

        for i, frame in enumerate(lip_frames):
            motion = motion_seq[i]

            # Apply subtle rotation only (lip sync already handled by MuseTalk)
            h, w = frame.shape[:2]
            pitch, yaw, roll = motion[:3] * 0.5  # Reduce intensity (lip sync already applied)

            # Rotation matrix
            center = (w // 2, h // 2)
            angle = float(np.degrees(roll))
            M = cv2.getRotationMatrix2D(center, angle, 1.0)

            # Add translation
            M[0, 2] += float(yaw * w * 0.03)
            M[1, 2] += float(pitch * h * 0.03)

            # Apply transform
            animated_frame = cv2.warpAffine(
                frame, M, (w, h),
                flags=cv2.INTER_LINEAR,
                borderMode=cv2.BORDER_REFLECT_101,
            )

            animated.append(animated_frame)

        return animated

    def _apply_hand_gestures(
        self,
        frames: List[np.ndarray],
        audio_energy: np.ndarray,
        fps: int,
    ) -> List[np.ndarray]:
        """
        Apply subtle hand/arm gesture effects synchronized with speech.

        Creates natural-looking hand movements by:
        1. Detecting emphasis points in speech (high audio energy)
        2. Applying smooth sinusoidal movements to lower body region
        3. Adding subtle "breathing" movement throughout

        Args:
            frames: List of avatar frames
            audio_energy: Audio energy per frame (normalized 0-1)
            fps: Frames per second

        Returns:
            List of frames with gesture effects applied
        """
        if not frames:
            return frames

        num_frames = len(frames)
        h, w = frames[0].shape[:2]

        # Normalize audio energy to 0-1 range
        if len(audio_energy) > 0:
            energy_min = np.min(audio_energy)
            energy_max = np.max(audio_energy)
            if energy_max > energy_min:
                energy_norm = (audio_energy - energy_min) / (energy_max - energy_min)
            else:
                energy_norm = np.zeros_like(audio_energy)
        else:
            energy_norm = np.zeros(num_frames)

        # Ensure energy array matches frame count
        if len(energy_norm) < num_frames:
            energy_norm = np.pad(energy_norm, (0, num_frames - len(energy_norm)), mode='edge')
        elif len(energy_norm) > num_frames:
            energy_norm = energy_norm[:num_frames]

        # Smooth the energy for natural gesture transitions
        from scipy.ndimage import gaussian_filter1d
        energy_smooth = gaussian_filter1d(energy_norm, sigma=fps * 0.3)  # 300ms smoothing

        # Gesture parameters
        gesture_region_top = int(h * 0.5)  # Apply gestures to bottom 50% of frame
        breathing_freq = 0.2  # Breathing cycles per second (subtle)
        gesture_freq = 0.8  # Main gesture frequency

        animated_frames = []

        for i, frame in enumerate(frames):
            t = i / fps  # Time in seconds
            energy = energy_smooth[i]

            # Base breathing movement (subtle, always present)
            breathing = np.sin(2 * np.pi * breathing_freq * t) * 0.003

            # Speech-driven gesture movement (more intense during high energy)
            gesture_intensity = energy * 0.015  # Scale gesture with speech energy

            # Multiple frequencies for natural movement
            gesture_x = (
                np.sin(2 * np.pi * gesture_freq * t) * gesture_intensity +
                np.sin(2 * np.pi * gesture_freq * 1.7 * t) * gesture_intensity * 0.3
            )
            gesture_y = (
                np.cos(2 * np.pi * gesture_freq * 0.8 * t) * gesture_intensity * 0.5 +
                breathing
            )

            # Create transformation for gesture region
            # We'll apply a subtle perspective/affine warp to bottom half

            # Source points (original corners of gesture region)
            src_pts = np.float32([
                [0, gesture_region_top],
                [w, gesture_region_top],
                [w, h],
                [0, h]
            ])

            # Destination points (with gesture movement applied)
            # Movement increases toward the bottom of the frame
            move_x = gesture_x * w
            move_y = gesture_y * h

            dst_pts = np.float32([
                [0, gesture_region_top],  # Top corners stay fixed
                [w, gesture_region_top],
                [w + move_x * 0.5, h + move_y],  # Bottom right moves
                [0 - move_x * 0.5, h + move_y]   # Bottom left moves opposite
            ])

            # Get perspective transform matrix
            M = cv2.getPerspectiveTransform(src_pts, dst_pts)

            # Apply transform only to gesture region
            gesture_region = frame[gesture_region_top:, :].copy()

            # Create a slightly larger canvas to handle edge cases
            canvas_h = h - gesture_region_top + int(abs(move_y) * 2) + 10
            canvas_w = w + int(abs(move_x) * 2) + 10

            # Apply perspective transform to gesture region
            warped_region = cv2.warpPerspective(
                gesture_region,
                M,
                (w, h - gesture_region_top),
                flags=cv2.INTER_LINEAR,
                borderMode=cv2.BORDER_REFLECT_101
            )

            # Composite result
            result = frame.copy()
            result[gesture_region_top:, :] = warped_region

            # Add subtle scale breathing effect to entire frame
            scale = 1.0 + breathing * 0.5
            if abs(scale - 1.0) > 0.001:
                center = (w // 2, h // 2)
                M_scale = cv2.getRotationMatrix2D(center, 0, scale)
                result = cv2.warpAffine(
                    result, M_scale, (w, h),
                    flags=cv2.INTER_LINEAR,
                    borderMode=cv2.BORDER_REFLECT_101
                )

            animated_frames.append(result)

        logger.info(f"Applied hand gesture effects to {len(animated_frames)} frames")
        return animated_frames

    def _post_process_frames(self, frames: List[np.ndarray]) -> List[np.ndarray]:
        """Apply post-processing: 7-frame Gaussian temporal smoothing.

        Uses GPU F.conv1d in fp16 when CUDA is available, falling back
        to vectorised numpy.

        Kernel: [0.03, 0.11, 0.22, 0.28, 0.22, 0.11, 0.03] (sigma ~ 1.2 frames).
        Wider kernel suppresses eye/face twitching while preserving lip sync.
        """
        n = len(frames)
        if n < 3:
            return list(frames)

        # Try GPU temporal smoothing first
        try:
            import torch
            if torch.cuda.is_available():
                return self._temporal_smooth_gpu(frames)
        except Exception as e:
            logger.debug(f"GPU temporal smoothing failed: {e}, using numpy fallback")

        return self._temporal_smooth_numpy(frames)

    def _temporal_smooth_gpu(self, frames: List[np.ndarray]) -> List[np.ndarray]:
        """GPU-accelerated temporal smoothing using F.conv1d in fp16.

        Processes frames in chunks to limit VRAM. Applies 1D convolution
        along the temporal axis with replicate padding.  fp16 halves VRAM
        and doubles throughput on tensor cores (values 0-255 fit fine).
        """
        import torch
        import torch.nn.functional as F

        n = len(frames)
        h, w, c = frames[0].shape
        device = torch.device('cuda')
        pixels = h * w
        # fp16 uses half the VRAM → double the chunk size vs fp32
        chunk_size = max(40, min(400, 400 * 512 * 512 // max(pixels, 1)))

        # 7-frame Gaussian kernel (sigma ~1.2): wider = less twitching
        kernel = torch.tensor(
            [0.03, 0.11, 0.22, 0.28, 0.22, 0.11, 0.03],
            dtype=torch.float16, device=device,
        ).view(1, 1, 7)

        # Stack all frames on CPU once (avoids repeated np.stack per chunk)
        all_frames = np.stack(frames)  # [N, H, W, C] uint8

        result_parts = []

        for chunk_start in range(0, n, chunk_size):
            chunk_end = min(chunk_start + chunk_size, n)
            T = chunk_end - chunk_start

            # Upload chunk directly as uint8, convert to fp16 on GPU (faster than CPU fp32 conversion)
            t_tensor = torch.from_numpy(all_frames[chunk_start:chunk_end]).to(device=device, dtype=torch.float16)

            # [T, H, W, C] -> [H*W*C, 1, T]
            flat = t_tensor.permute(1, 2, 3, 0).reshape(-1, 1, T)

            padded = F.pad(flat, (3, 3), mode='replicate')
            smoothed = F.conv1d(padded, kernel)  # [HWC, 1, T]

            # Reshape back: [HWC, 1, T] -> [T, H, W, C]
            out = smoothed.squeeze(1).reshape(h, w, c, T).permute(3, 0, 1, 2)
            result_parts.append(out.clamp(0, 255).byte().cpu().numpy())

            del t_tensor, flat, padded, smoothed, out

        # Concatenate all parts at once instead of per-frame list extend
        result = np.concatenate(result_parts, axis=0)
        logger.info(f"GPU temporal smoothing: {n} frames (fp16, chunk={chunk_size})")
        return list(result)

    def _temporal_smooth_numpy(self, frames: List[np.ndarray]) -> List[np.ndarray]:
        """Numpy fallback for temporal smoothing (CPU).

        7-frame Gaussian kernel matching the GPU path.
        """
        n = len(frames)

        if n < 5:
            # 3-frame fallback for very short clips
            prev_arr = np.array(frames[:-2], dtype=np.float32)
            curr_arr = np.array(frames[1:-1], dtype=np.float32)
            next_arr = np.array(frames[2:], dtype=np.float32)
            smoothed = np.clip(
                prev_arr * 0.15 + curr_arr * 0.70 + next_arr * 0.15,
                0, 255,
            ).astype(np.uint8)
            return [frames[0]] + list(smoothed) + [frames[-1]]

        if n < 7:
            # 5-frame fallback for short clips
            f0 = np.array(frames[:-4], dtype=np.float32)
            f1 = np.array(frames[1:-3], dtype=np.float32)
            f2 = np.array(frames[2:-2], dtype=np.float32)
            f3 = np.array(frames[3:-1], dtype=np.float32)
            f4 = np.array(frames[4:], dtype=np.float32)
            smoothed = np.clip(
                f0 * 0.06 + f1 * 0.24 + f2 * 0.40 + f3 * 0.24 + f4 * 0.06,
                0, 255,
            ).astype(np.uint8)
            return [frames[0], frames[1]] + list(smoothed) + [frames[-2], frames[-1]]

        # 7-frame Gaussian kernel [0.03, 0.11, 0.22, 0.28, 0.22, 0.11, 0.03]
        f0 = np.array(frames[:-6], dtype=np.float32)
        f1 = np.array(frames[1:-5], dtype=np.float32)
        f2 = np.array(frames[2:-4], dtype=np.float32)
        f3 = np.array(frames[3:-3], dtype=np.float32)
        f4 = np.array(frames[4:-2], dtype=np.float32)
        f5 = np.array(frames[5:-1], dtype=np.float32)
        f6 = np.array(frames[6:], dtype=np.float32)

        smoothed = np.clip(
            f0 * 0.03 + f1 * 0.11 + f2 * 0.22 + f3 * 0.28
            + f4 * 0.22 + f5 * 0.11 + f6 * 0.03,
            0, 255,
        ).astype(np.uint8)

        # Edge frames: use 3-frame kernel
        edge_frames = []
        for idx in [1, 2, n - 3, n - 2]:
            lo = max(0, idx - 1)
            hi = min(n, idx + 2)
            avg = np.clip(
                np.mean([np.array(frames[j], dtype=np.float32) for j in range(lo, hi)], axis=0),
                0, 255,
            ).astype(np.uint8)
            edge_frames.append(avg)

        processed = [frames[0], edge_frames[0], edge_frames[1]]
        processed.extend(smoothed)
        processed.extend([edge_frames[2], edge_frames[3], frames[-1]])
        return processed

    def _gpu_upscale_frames(
        self, frames: List[np.ndarray], factor: int,
    ) -> Tuple[List[np.ndarray], bool]:
        """Upscale frames on GPU using PyTorch bicubic interpolation.

        ~10-50x faster than ffmpeg CPU lanczos for batch upscaling.
        Processes in GPU batches of 8 frames to limit VRAM (~150 MB/batch).

        Args:
            frames: List of BGR uint8 frames.
            factor: Integer upscale factor (e.g. 2).

        Returns:
            (frames, gpu_success) — if GPU unavailable, returns originals + False
            so the caller can fall back to ffmpeg CPU scaling.
        """
        if factor <= 1 or not frames:
            return frames, False

        try:
            import torch
            import torch.nn.functional as F

            if not torch.cuda.is_available():
                return frames, False

            device = torch.device('cuda')
            h, w = frames[0].shape[:2]
            out_h = (h * factor) - ((h * factor) % 2)
            out_w = (w * factor) - ((w * factor) % 2)

            upscaled = []
            batch_size = 8

            with torch.inference_mode():
                for i in range(0, len(frames), batch_size):
                    batch = frames[i:i + batch_size]
                    arr = np.stack(batch)
                    # [N, H, W, 3] uint8 → [N, 3, H, W] float32 on GPU
                    t = torch.from_numpy(arr).permute(0, 3, 1, 2).float().to(device)
                    t_up = F.interpolate(
                        t, size=(out_h, out_w), mode='bicubic', align_corners=False,
                    )
                    out = t_up.clamp(0, 255).byte().permute(0, 2, 3, 1).cpu().numpy()
                    upscaled.extend(list(out))

            logger.info(f"GPU upscaled {len(frames)} frames: {w}x{h} → {out_w}x{out_h} (bicubic)")
            return upscaled, True

        except Exception as e:
            logger.warning(f"GPU upscale failed ({e}), will use ffmpeg CPU scaling")
            return frames, False

    async def _encode_video(
        self,
        frames: List[np.ndarray],
        audio_path: str,
        fps: int,
    ) -> str:
        """Encode frames + audio into MP4 via direct ffmpeg pipe.

        Single-pass encode — pipes raw frames into ffmpeg, no temp file.
        When render_max_dim < output_max_dim, applies lanczos upscale during
        encode (zero extra memory, handled inside ffmpeg's filter graph).
        """
        video_id = str(uuid.uuid4())
        final_video_path = os.path.join(self.output_dir, f"{video_id}.mp4")

        h, w = frames[0].shape[:2]

        # Upscale in ffmpeg if rendering below output resolution
        scale_filter = []
        out_dim = self.output_max_dim
        if out_dim > max(h, w):
            scale = out_dim / max(h, w)
            out_w = int(w * scale) - (int(w * scale) % 2)
            out_h = int(h * scale) - (int(h * scale) % 2)
            scale_filter = ["-vf", f"scale={out_w}:{out_h}:flags=lanczos"]
            logger.info(f"ffmpeg upscale: {w}x{h} → {out_w}x{out_h} (lanczos)")

        base_input = [
            "ffmpeg", "-y", "-hide_banner", "-loglevel", "error",
            "-f", "rawvideo", "-pix_fmt", "bgr24",
            "-s", f"{w}x{h}", "-r", str(fps),
            "-i", "pipe:0",
            "-i", audio_path,
            "-map", "0:v:0", "-map", "1:a:0",
        ] + scale_filter + [
            "-pix_fmt", "yuv420p",
            "-threads", "0",
        ]

        # Pre-serialize all frames to a single bytes buffer (avoids per-frame tobytes overhead)
        raw_bytes = b"".join(f.tobytes() for f in frames)

        async def _stream_to_ffmpeg(cmd):
            proc = await asyncio.create_subprocess_exec(
                *cmd,
                stdin=asyncio.subprocess.PIPE,
                stdout=asyncio.subprocess.PIPE,
                stderr=asyncio.subprocess.PIPE,
            )
            try:
                # Write entire buffer at once — much faster than per-frame writes
                proc.stdin.write(raw_bytes)
                proc.stdin.close()
                _, stderr = await proc.communicate()
                return proc.returncode, stderr.decode(errors='replace')
            except Exception as e:
                try:
                    proc.kill()
                except ProcessLookupError:
                    pass
                return -1, str(e)

        # libx264 ultrafast (CPU path — NVENC unavailable on compute GPUs)
        libx264_cmd = base_input + [
            "-c:v", "libx264", "-preset", "ultrafast", "-crf", "20",
            "-c:a", "aac", "-b:a", "192k",
            "-shortest", "-movflags", "+faststart",
            final_video_path,
        ]
        rc, stderr = await _stream_to_ffmpeg(libx264_cmd)
        if rc == 0:
            return final_video_path
        logger.warning(f"Full video encoding failed: {stderr}")

        return final_video_path

    async def _encode_hls(
        self,
        video_path: str,
        segment_duration: float = 0.5,  # Reduced to 0.5s for faster first-frame
    ) -> dict:
        """
        Convert MP4 video to HLS format for low-latency streaming.

        Optimized for minimal latency in conversational AI:
        - 0.5 second segments (faster first-frame display)
        - Keyframe every 0.5s (each segment starts with keyframe)
        - Independent segments (can decode without previous segments)
        - fMP4 segments (lower overhead than mpegts)

        Args:
            video_path: Path to input MP4 video
            segment_duration: Duration of each HLS segment (default 0.5s for low latency)

        Returns:
            dict with hls_dir, playlist_path, segment_paths
        """
        try:
            import subprocess

            video_id = os.path.splitext(os.path.basename(video_path))[0]
            hls_dir = os.path.join(self.output_dir, f"{video_id}_hls")
            os.makedirs(hls_dir, exist_ok=True)

            playlist_path = os.path.join(hls_dir, "playlist.m3u8")
            segment_pattern = os.path.join(hls_dir, "segment%03d.ts")

            # Calculate keyframe interval (GOP size) - keyframe every segment
            # At 25fps, 0.5s = 12-13 frames
            keyframe_interval = int(self.fps * segment_duration)

            hls_cmd = [
                "ffmpeg", "-y", "-hide_banner", "-loglevel", "error",
                "-i", video_path,
                "-c:v", "libx264",
                "-preset", "ultrafast",
                "-profile:v", "high",
                "-level", "4.2",
                "-crf", "20",
                "-threads", "0",
                # Keyframe settings — each segment starts with keyframe
                "-g", str(keyframe_interval),
                "-keyint_min", str(keyframe_interval),
                "-sc_threshold", "0",
                # Audio
                "-c:a", "aac",
                "-b:a", "192k",
                "-ar", "44100",
                "-ac", "2",
                # HLS settings
                "-hls_time", str(segment_duration),
                "-hls_list_size", "0",
                "-hls_flags", "independent_segments+split_by_time",
                "-hls_segment_type", "mpegts",
                "-hls_segment_filename", segment_pattern,
                "-f", "hls",
                playlist_path,
            ]
            result = subprocess.run(
                hls_cmd, capture_output=True, text=True, timeout=120,
            )
            if result.returncode != 0:
                logger.warning(f"HLS conversion failed: {result.stderr}")
                return {"hls_dir": None, "playlist_path": None, "segment_paths": []}

            # Get list of segment files
            segment_paths = sorted([
                os.path.join(hls_dir, f) for f in os.listdir(hls_dir)
                if f.endswith(".ts")
            ])

            logger.info(f"HLS conversion complete: {len(segment_paths)} segments")

            return {
                "hls_dir": hls_dir,
                "playlist_path": playlist_path,
                "segment_paths": segment_paths,
            }

        except Exception as e:
            logger.warning(f"HLS conversion failed: {e}")
            return {"hls_dir": None, "playlist_path": None, "segment_paths": []}

    async def generate_streaming_frames(
        self,
        source_image: np.ndarray,
        audio_chunk: np.ndarray,
        sample_rate: int = 16000,
        fps: int = 25,
    ) -> List[np.ndarray]:
        """
        Generate frames for a single audio chunk (for real-time streaming).
        Used with Agora for live avatar streaming.

        Args:
            source_image: Avatar image
            audio_chunk: Short audio segment (~200ms)
            sample_rate: Audio sample rate
            fps: Target FPS

        Returns:
            List of frames for this chunk
        """
        source_image = self._prepare_source_image(source_image)

        duration = len(audio_chunk) / sample_rate
        num_frames = max(1, int(duration * fps))

        mel_chunks = self.musetalk.audio_to_mel_chunks(audio_chunk, sample_rate, fps)

        if len(mel_chunks) == 0:
            return [source_image.copy()]

        lip_frames = self.musetalk.generate_lip_frames(source_image, mel_chunks)
        return lip_frames[:num_frames]

    async def generate_talking_video_progressive(
        self,
        source_image: np.ndarray,
        audio_data: np.ndarray,
        audio_path: str,
        sample_rate: int = 16000,
        fps: int = 25,
        segment_callback: Optional[Callable[[int, str], Awaitable[None]]] = None,
        job_id: Optional[str] = None,
        segment_duration: float = 2.0,
        background_image_path: Optional[str] = None,
        progress_callback: Optional[Callable[[str, str], Awaitable[None]]] = None,
        avatar_image_url: Optional[str] = None,
    ) -> dict:
        """
        Generate talking video with progressive HLS segment output.

        Segments are generated and uploaded progressively, allowing
        clients to start playback before the entire video is ready.

        Args:
            source_image: Avatar image (BGR, any resolution)
            audio_data: Audio waveform (mono, float32)
            audio_path: Path to audio file (for muxing)
            sample_rate: Audio sample rate
            fps: Output video FPS
            segment_callback: Async callback(segment_index, segment_path) called when each segment is ready
            job_id: Job ID for organizing output files
            segment_duration: Duration of each HLS segment in seconds
            background_image_path: Optional path to background image
            progress_callback: Optional async callback for progress updates (stage: str, message: str)
            avatar_image_url: Avatar URL used as cache key for reusing prepared image/mask

        Returns:
            dict with video_path, hls_playlist, duration, num_frames
        """
        self.fps = fps
        job_id = job_id or str(uuid.uuid4())
        duration = len(audio_data) / sample_rate
        num_frames = int(duration * fps)
        frames_per_segment = int(segment_duration * fps)

        logger.info(f"[{job_id}] Progressive video generation: {duration:.1f}s, {num_frames} frames")

        # Helper to send progress updates
        async def notify_progress(stage: str, message: str):
            if progress_callback:
                try:
                    await progress_callback(stage, message)
                except Exception as e:
                    logger.warning(f"Progress callback failed: {e}")

        # Create HLS output directory
        hls_dir = os.path.join(self.output_dir, f"{job_id}_hls")
        os.makedirs(hls_dir, exist_ok=True)

        # Load background image if provided
        background_image = None
        if background_image_path:
            await notify_progress("loading_background", "Loading background image...")
            background_image = self._load_background_image(background_image_path)

        # === PRIMARY PATH: LivePortrait + MuseTalk (head only, fast) ===
        if self.liveportrait.neural_available and self.musetalk.neural_available:
            from config.settings import settings as _prog_settings
            # Prepare source image at output_max_dim resolution (preserving aspect ratio)
            source_prepared = self._get_or_prepare_source_image(source_image, avatar_image_url)

            # Pre-compute alpha mask from CLEAN source image
            cached_alpha = None
            if background_image is not None:
                if avatar_image_url and self.avatar_cache:
                    cached_alpha = self.avatar_cache.load_alpha_mask(avatar_image_url)
                if cached_alpha is None:
                    await notify_progress("removing_background", "Computing background removal mask...")
                    logger.info(f"[{job_id}] Pre-computing alpha mask from clean source image...")
                    _, cached_alpha = self._remove_background(source_prepared)
                    if avatar_image_url and self.avatar_cache:
                        self.avatar_cache.save_alpha_mask(avatar_image_url, cached_alpha)
                else:
                    logger.info(f"[{job_id}] Using cached alpha mask")

            # Extract all audio features upfront
            await notify_progress("extracting_audio", "Extracting audio features...")
            logger.info(f"[{job_id}] Extracting audio features...")
            mel_chunks = await asyncio.to_thread(
                self.musetalk.audio_to_mel_chunks, audio_data, sample_rate, fps,
            )
            audio_energy = np.mean(np.abs(mel_chunks), axis=(1, 2))

            # LivePortrait neural + MuseTalk lip sync
            # Try cached LP features first (skip expensive F + M neural forward pass)
            await notify_progress("applying_animation", "Rendering face animation (LivePortrait neural)...")
            source_info = None
            if avatar_image_url and self.avatar_cache:
                source_info = self.avatar_cache.load_source_info(
                    avatar_image_url, source_prepared.shape,
                )
            if source_info is None:
                logger.info(f"[{job_id}] Extracting source features (LivePortrait neural)...")
                source_info = await asyncio.to_thread(
                    self.liveportrait.extract_source_info, source_prepared,
                )
                if source_info is not None and avatar_image_url and self.avatar_cache:
                    self.avatar_cache.save_source_info(avatar_image_url, source_info)
            else:
                logger.info(f"[{job_id}] Using cached LP source features (skipped neural extraction)")

            if source_info is not None:
                logger.info(f"[{job_id}] Generating driving keypoints...")
                driving_kps = self.liveportrait.generate_driving_keypoints(
                    audio_energy, num_frames, fps, source_info['kp_info'],
                )

                logger.info(f"[{job_id}] Batched LP rendering {num_frames} frames (batch={_prog_settings.lp_render_batch_size})...")
                await notify_progress(
                    "applying_animation",
                    f"Batched LP rendering {num_frames} frames...",
                )
                rendered_faces = await asyncio.to_thread(
                    self.liveportrait.render_frames_batched,
                    source_info['feature_3d'],
                    source_info['kp_source'],
                    driving_kps,
                    _prog_settings.lp_render_batch_size,
                )
                logger.info(f"[{job_id}] LP batched render complete: {len(rendered_faces)} faces, pasting back...")
                lp_frames = await asyncio.to_thread(
                    self.liveportrait.paste_back_batched,
                    rendered_faces, source_prepared, source_info['face_data'],
                )
                logger.info(f"[{job_id}] LP paste_back complete: {len(lp_frames)} frames")

                await notify_progress("generating_lip_sync", "Generating lip-synced frames (MuseTalk on LP frames)...")
                logger.info(f"[{job_id}] Lip sync (MuseTalk on LP frames)...")
                lp_face_box = self._tight_face_box_from_landmarks(
                    source_info['face_data']['landmarks'], source_prepared.shape,
                )
                animated_frames = await asyncio.to_thread(
                    self.musetalk.generate_lip_frames,
                    source_prepared, mel_chunks, lp_frames, lp_face_box,
                )
            else:
                logger.warning(f"[{job_id}] LP face detection failed, using MuseTalk + CV2 head motion")
                await notify_progress("generating_lip_sync", "Generating lip-synced frames...")
                lip_frames = await asyncio.to_thread(
                    self.musetalk.generate_lip_frames, source_prepared, mel_chunks,
                )
                await notify_progress("applying_animation", "Applying head animation...")
                animated_frames = await self._apply_head_motion(lip_frames, audio_energy, fps)

            # Post-process (temporal smoothing)
            await notify_progress("post_processing", "Post-processing frames...")
            logger.info(f"[{job_id}] Post-processing frames...")
            final_frames = self._post_process_frames(animated_frames)

            # Batched 2x upscale with Real-ESRGAN (skipped when working at high res)
            if not _prog_settings.skip_neural_upscale:
                await notify_progress("upscaling", "Upscaling frames (Real-ESRGAN 2x batched)...")
                logger.info(f"[{job_id}] Batched Real-ESRGAN 2x upscale on {len(final_frames)} LP+MT frames...")
                final_frames = self._upscale_frames_batched(final_frames)
            else:
                logger.info(f"[{job_id}] Skipping Real-ESRGAN (skip_neural_upscale=True, ffmpeg will upscale during encode)")

            # Composite with background image
            if background_image is not None:
                await notify_progress("compositing", "Compositing with background image...")
                final_frames = self._composite_with_background(
                    final_frames, background_image,
                    cached_alpha_mask=cached_alpha,
                    avatar_image_url=avatar_image_url,
                )

        # === SECONDARY PATH: EchoMimicV3 Flash Pro (full body) ===
        elif self.echomimic and self.echomimic.neural_available:
            from config.settings import settings as _prog_settings
            await notify_progress("generating_animation", "Generating full-body animation (EchoMimicV3)...")
            logger.info(f"[{job_id}] Generating full-body animation (EchoMimicV3 Flash Pro)...")
            animated_frames = await self.echomimic.generate_frames(
                source_image=source_image,
                audio_path=audio_path,
                audio_data=audio_data,
                sample_rate=sample_rate,
                fps=fps,
            )

            # Post-process (temporal smoothing)
            await notify_progress("post_processing", "Post-processing frames...")
            logger.info(f"[{job_id}] Post-processing frames...")
            final_frames = self._post_process_frames(animated_frames)

            # Per-frame BG removal (body moves, single mask won't work)
            per_frame_masks = None
            if background_image is not None and self.birefnet_model is not None:
                await notify_progress("removing_background", "Computing per-frame background masks (BiRefNet)...")
                logger.info(f"[{job_id}] Computing per-frame alpha masks (BiRefNet)...")
                self._reset_temporal_state()
                per_frame_masks = []
                for i, frame in enumerate(final_frames):
                    mask = self._remove_background_per_frame(frame, ema_alpha=0.8)
                    per_frame_masks.append(mask)
                    if i > 0 and i % 50 == 0:
                        logger.info(f"  Per-frame BG removal: {i}/{len(final_frames)}")
                        await notify_progress(
                            "removing_background",
                            f"Background mask {i}/{len(final_frames)}...",
                        )
                    await asyncio.sleep(0)
                self._reset_temporal_state()

            # Batched 2x upscale with Real-ESRGAN (skipped when working at high res)
            if not _prog_settings.skip_neural_upscale:
                await notify_progress("upscaling", "Upscaling frames (Real-ESRGAN 2x batched)...")
                logger.info(f"[{job_id}] Batched Real-ESRGAN 2x upscale on {len(final_frames)} EchoMimicV3 frames...")
                final_frames = self._upscale_frames_batched(final_frames)
            else:
                logger.info(f"[{job_id}] Skipping Real-ESRGAN (skip_neural_upscale=True)")

            # Composite with background image
            if background_image is not None:
                await notify_progress("compositing", "Compositing with background image...")
                final_frames = self._composite_with_background(
                    final_frames, background_image,
                    per_frame_masks=per_frame_masks,
                )

        # === NO PIPELINE AVAILABLE ===
        else:
            raise RuntimeError(
                "No lip-sync pipeline available. "
                "Check that LivePortrait + MuseTalk or EchoMimicV3 models loaded successfully."
            )

        # Generate segments progressively (parallel async encoding)
        from config.settings import settings as _enc_settings
        segment_paths = []
        playlist_entries = []

        total_segments = (len(final_frames) + frames_per_segment - 1) // frames_per_segment
        parallel = max(1, _enc_settings.hls_parallel_encodes)
        await notify_progress("encoding_segments", f"Encoding {total_segments} HLS segments ({parallel} parallel)...")
        logger.info(f"[{job_id}] Encoding {total_segments} HLS segments ({parallel} parallel)...")

        # Prepare all segment data (audio files, frame slices)
        segments_meta = []
        for seg_idx in range(total_segments):
            start_frame = seg_idx * frames_per_segment
            end_frame = min(start_frame + frames_per_segment, len(final_frames))
            seg_frames = final_frames[start_frame:end_frame]

            start_sample = int(start_frame / fps * sample_rate)
            end_sample = int(end_frame / fps * sample_rate)
            seg_audio = audio_data[start_sample:end_sample]

            audio_seg_path = os.path.join(self.temp_dir, f"{job_id}_seg{seg_idx}.wav")
            await self._save_audio_segment(seg_audio, sample_rate, audio_seg_path)

            seg_path = os.path.join(hls_dir, f"segment{seg_idx:03d}.ts")
            segments_meta.append({
                "idx": seg_idx,
                "frames": seg_frames,
                "audio_path": audio_seg_path,
                "seg_path": seg_path,
                "duration": len(seg_frames) / fps,
            })

        # Parallel encoding with semaphore + ordered callbacks
        sem = asyncio.Semaphore(parallel)
        events = [asyncio.Event() for _ in segments_meta]

        async def _encode_one(seg):
            async with sem:
                await self._encode_hls_segment(
                    seg["frames"], seg["audio_path"], seg["seg_path"], fps,
                )
            events[seg["idx"]].set()

        encode_tasks = [asyncio.create_task(_encode_one(seg)) for seg in segments_meta]

        # Drain callbacks in order (fires ASAP as each segment completes)
        for seg in segments_meta:
            await events[seg["idx"]].wait()
            segment_paths.append(seg["seg_path"])
            playlist_entries.append({
                "duration": seg["duration"],
                "path": os.path.basename(seg["seg_path"]),
            })

            if os.path.exists(seg["audio_path"]):
                os.remove(seg["audio_path"])

            if segment_callback:
                try:
                    await segment_callback(seg["idx"], seg["seg_path"])
                except Exception as e:
                    logger.warning(f"Segment callback failed: {e}")

            logger.info(f"[{job_id}] Segment {seg['idx']}/{total_segments} ready: {seg['duration']:.2f}s")

        await asyncio.gather(*encode_tasks, return_exceptions=True)

        # Write HLS playlist
        playlist_path = os.path.join(hls_dir, "playlist.m3u8")
        self._write_hls_playlist(playlist_path, playlist_entries)

        # Concatenate segments into MP4 (no re-encode — near-instant)
        logger.info(f"[{job_id}] Concatenating segments into MP4...")
        video_path = await self._concat_segments_to_mp4(segment_paths, audio_path)
        if not video_path:
            # Fallback: full encode if concat failed
            logger.info(f"[{job_id}] Concat failed, falling back to full encode...")
            video_path = await self._encode_video(final_frames, audio_path, fps)

        return {
            "video_path": video_path,
            "hls_dir": hls_dir,
            "hls_playlist": playlist_path,
            "segment_paths": segment_paths,
            "duration": duration,
            "num_frames": len(final_frames),
            "fps": fps,
        }

    async def _save_audio_segment(
        self,
        audio_data: np.ndarray,
        sample_rate: int,
        output_path: str
    ):
        """Save audio segment to WAV file."""
        import soundfile as sf
        sf.write(output_path, audio_data, sample_rate)

    async def _probe_nvenc(self):
        """Quick NVENC availability check (runs once, caches result)."""
        if self._nvenc_available is not None:
            return self._nvenc_available
        try:
            proc = await asyncio.create_subprocess_exec(
                "ffmpeg", "-hide_banner", "-f", "lavfi",
                "-i", "nullsrc=s=16x16:d=0.04:r=25",
                "-c:v", "h264_nvenc", "-f", "null", "-",
                stdout=asyncio.subprocess.PIPE,
                stderr=asyncio.subprocess.PIPE,
            )
            await proc.communicate()
            self._nvenc_available = proc.returncode == 0
        except Exception:
            self._nvenc_available = False
        logger.info(f"NVENC {'available' if self._nvenc_available else 'unavailable'}")
        return self._nvenc_available

    async def _encode_hls_segment(
        self,
        frames: List[np.ndarray],
        audio_path: str,
        output_path: str,
        fps: int,
    ):
        """Encode a single HLS segment asynchronously via ffmpeg pipe.

        Pipes raw BGR frames into ffmpeg with -vf scale for upscaling
        (skips GPU upscale — 4x less pipe data, faster for libx264 path).
        Uses asyncio subprocess for true parallel segment encoding.
        """
        h, w = frames[0].shape[:2]

        # Upscale via ffmpeg filter when rendering below output resolution
        scale_filter = []
        out_dim = self.output_max_dim
        if out_dim > max(h, w):
            scale = out_dim / max(h, w)
            out_w = int(w * scale) - (int(w * scale) % 2)
            out_h = int(h * scale) - (int(h * scale) % 2)
            scale_filter = ["-vf", f"scale={out_w}:{out_h}:flags=lanczos"]

        base_input = [
            "ffmpeg", "-y", "-hide_banner", "-loglevel", "error",
            "-f", "rawvideo", "-pix_fmt", "bgr24",
            "-s", f"{w}x{h}", "-r", str(fps),
            "-i", "pipe:0",
            "-i", audio_path,
            "-map", "0:v:0", "-map", "1:a:0",
        ] + scale_filter + [
            "-pix_fmt", "yuv420p",
        ]

        raw_bytes = b"".join(f.tobytes() for f in frames)

        cmd = base_input + [
            "-threads", "4",
            "-c:v", "libx264", "-preset", "ultrafast",
            "-tune", "zerolatency", "-crf", "23",
            "-c:a", "aac", "-b:a", "128k",
            "-shortest", "-f", "mpegts", output_path,
        ]

        try:
            proc = await asyncio.create_subprocess_exec(
                *cmd,
                stdin=asyncio.subprocess.PIPE,
                stdout=asyncio.subprocess.PIPE,
                stderr=asyncio.subprocess.PIPE,
            )
            _, stderr = await proc.communicate(input=raw_bytes)
            if proc.returncode != 0:
                logger.warning(f"Segment encoding failed: {stderr.decode(errors='replace')}")
        except Exception as e:
            logger.warning(f"Segment encoding error: {e}")

    async def _concat_segments_to_mp4(
        self,
        segment_paths: List[str],
        audio_path: str,
    ) -> str:
        """Concatenate HLS TS segments into a single MP4 without re-encoding video.

        Uses ffmpeg concat demuxer with -c:v copy (near-instant, no transcoding).
        Audio is re-encoded from the original file for clean joins.
        """
        import subprocess

        video_id = str(uuid.uuid4())
        final_video_path = os.path.join(self.output_dir, f"{video_id}.mp4")
        list_path = os.path.join(self.temp_dir, f"{video_id}_concat.txt")

        try:
            # Write concat list file with absolute paths
            # (relative paths break if ffmpeg's cwd differs from Python's)
            with open(list_path, "w") as f:
                for seg in segment_paths:
                    f.write(f"file '{os.path.abspath(seg)}'\n")

            cmd = [
                "ffmpeg", "-y", "-hide_banner", "-loglevel", "error",
                "-f", "concat", "-safe", "0",
                "-i", list_path,
                "-i", audio_path,
                "-map", "0:v:0", "-map", "1:a:0",
                "-c:v", "copy",
                "-c:a", "aac", "-b:a", "192k",
                "-shortest",
                "-movflags", "+faststart",
                final_video_path,
            ]

            proc = subprocess.run(cmd, capture_output=True, timeout=30)
            if proc.returncode == 0:
                logger.info(f"Concatenated {len(segment_paths)} segments into MP4 (no re-encode)")
            else:
                logger.warning(
                    f"Segment concat failed: {proc.stderr.decode(errors='replace')}, "
                    f"falling back to full encode"
                )
                return ""

        except Exception as e:
            logger.warning(f"Segment concat error: {e}")
            return ""
        finally:
            if os.path.exists(list_path):
                os.remove(list_path)

        return final_video_path

    def _write_hls_playlist(self, playlist_path: str, entries: List[dict]):
        """Write HLS playlist file."""
        max_duration = max(e["duration"] for e in entries) if entries else 2.0

        lines = [
            "#EXTM3U",
            "#EXT-X-VERSION:3",
            f"#EXT-X-TARGETDURATION:{int(max_duration) + 1}",
            "#EXT-X-MEDIA-SEQUENCE:0",
        ]

        for entry in entries:
            lines.append(f"#EXTINF:{entry['duration']:.3f},")
            lines.append(entry["path"])

        lines.append("#EXT-X-ENDLIST")

        with open(playlist_path, "w") as f:
            f.write("\n".join(lines))

    @staticmethod
    def _tight_face_box_from_landmarks(
        landmarks: np.ndarray, image_shape: tuple,
    ) -> tuple:
        """Compute tight face bounding box from MediaPipe landmarks (5% padding).

        LivePortrait's face_data['bbox'] has 80% padding (for LP's own rendering),
        but MuseTalk's VAE needs the face to fill most of the 256x256 crop.
        This recomputes a tight box from LP's landmarks, matching what MuseTalk's
        own FacePreprocessor would produce.

        Args:
            landmarks: (478, 3) array of (x, y, z) in original image coordinates.
            image_shape: (h, w, ...) of the source image.

        Returns:
            (x_min, y_min, x_max, y_max) tight face bounding box.
        """
        h, w = image_shape[:2]
        x_min = max(0, int(landmarks[:, 0].min()))
        y_min = max(0, int(landmarks[:, 1].min()))
        x_max = min(w, int(landmarks[:, 0].max()))
        y_max = min(h, int(landmarks[:, 1].max()))

        pad_x = int((x_max - x_min) * 0.05)
        pad_y = int((y_max - y_min) * 0.05)
        return (
            max(0, x_min - pad_x),
            max(0, y_min - pad_y),
            min(w, x_max + pad_x),
            min(h, y_max + pad_y),
        )
