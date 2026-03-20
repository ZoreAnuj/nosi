"""
LivePortrait Service - Neural face animation from a single image.

Uses 5 neural modules from KwaiVGI/LivePortrait:
  F: AppearanceFeatureExtractor - extracts 3D feature volume from source face
  M: MotionExtractor - predicts canonical keypoints, head pose, and expression
  W: WarpingNetwork - warps source features using driving keypoints
  G: SPADEDecoder - decodes warped features to face image
  S: StitchingRetargetingNetwork - aligns driving keypoints with source position

Pipeline (per frame):
  source -> F(feature_3d) + M(kp_info)   [computed ONCE per source image]
  audio  -> driving rotation/translation  [per frame]
  stitch(kp_source, kp_driving) -> W(feature_3d, kp_s, kp_d) -> G(out) -> paste_back
"""

import contextlib
import numpy as np
import cv2
from collections import OrderedDict
from pathlib import Path
from typing import Optional, List
from loguru import logger

try:
    import torch
    TORCH_AVAILABLE = True
except ImportError:
    TORCH_AVAILABLE = False
    logger.warning("PyTorch not available - LivePortrait will not work")


class LivePortraitService:
    """LivePortrait neural face animation service.

    Public interface (called by video_composer.py):
      load_models()                              - load all 5 modules + face detector
      extract_source_info(source_image)          - F + M on source (run ONCE)
      generate_driving_keypoints(...)            - per-frame driving kps from audio energy
      render_frame_neural(f_3d, kp_s, kp_d)     - W -> G -> stitch -> face image
      paste_back(face, frame, face_data)         - paste rendered face into full frame
      neural_available: bool                     - True if all 5 models loaded

    Legacy (fallback when neural_available=False):
      detect_face(image)
      generate_motion_sequence(audio, frames, fps)
    """

    def __init__(self, model_path: str = "./models/liveportrait"):
        self.model_path = model_path
        self.device = "cuda" if TORCH_AVAILABLE and torch.cuda.is_available() else "cpu"

        # Neural modules
        self.appearance_extractor = None   # F
        self.motion_extractor = None       # M
        self.warping_module = None         # W
        self.spade_generator = None        # G
        self.stitching_net = None          # S

        # Face detection
        self.face_mesh = None

        # State
        self.is_loaded = False
        self.neural_available = False
        self.num_kp = 21

        logger.info(f"LivePortrait service initialized (device: {self.device})")

    # ------------------------------------------------------------------ #
    #                         Model Loading                                #
    # ------------------------------------------------------------------ #

    async def load_models(self):
        """Load LivePortrait models. Called by avatar_pipeline.py at startup."""
        if self.is_loaded:
            return

        await self._load_face_detector()

        if TORCH_AVAILABLE:
            try:
                self._load_neural_models()
                self._warmup_compiled_models()
                self.neural_available = True
                logger.info("LivePortrait neural models loaded successfully")
            except Exception as e:
                self.neural_available = False
                logger.warning(f"LivePortrait neural models not available: {e}")
                import traceback
                traceback.print_exc()
        else:
            logger.warning("PyTorch not available, LivePortrait neural disabled")

        self.is_loaded = True

    async def _load_face_detector(self):
        """Load MediaPipe face mesh for detection and cropping."""
        try:
            import mediapipe as mp
            self.face_mesh = mp.solutions.face_mesh.FaceMesh(
                static_image_mode=True,
                max_num_faces=1,
                refine_landmarks=True,
                min_detection_confidence=0.5,
            )
            logger.info("Face detector (MediaPipe) loaded")
        except Exception as e:
            logger.error(f"Failed to load face detector: {e}")
            raise

    def _load_neural_models(self):
        """Instantiate and load all 5 LivePortrait neural modules."""
        from .liveportrait_lib import (
            AppearanceFeatureExtractor,
            MotionExtractor,
            WarpingNetwork,
            SPADEDecoder,
            StitchingRetargetingNetwork,
        )

        model_dir = Path(self.model_path)
        device = torch.device(self.device)

        # Resolve checkpoint paths
        paths = {
            'F': model_dir / "appearance_feature_extractor.pth",
            'M': model_dir / "motion_extractor.pth",
            'W': model_dir / "warping_module.pth",
            'G': model_dir / "spade_generator.pth",
            'S': model_dir / "stitching_retargeting_module.pth",
        }
        if not paths['S'].exists():
            paths['S'] = model_dir / "stitching_retargeting.pth"

        missing = {k: p for k, p in paths.items() if not p.exists()}
        if missing:
            raise FileNotFoundError(
                f"Missing LivePortrait checkpoints: "
                f"{', '.join(f'{k}={p}' for k, p in missing.items())}"
            )

        def _load_sd(path):
            return torch.load(str(path), map_location=device, weights_only=False)

        use_fp16 = self.device == 'cuda'

        def _to_eval(model, half=False):
            model = model.to(device).eval()
            if half and use_fp16:
                model = model.half()
            return model

        # --- F: Appearance Feature Extractor (~3.3 MB) ---
        logger.info(f"Loading F (AppearanceFeatureExtractor)...")
        self.appearance_extractor = AppearanceFeatureExtractor(
            image_channel=3, block_expansion=64, num_down_blocks=2,
            max_features=512, reshape_channel=32, reshape_depth=16,
            num_resblocks=6,
        )
        self.appearance_extractor.load_state_dict(_load_sd(paths['F']))
        self.appearance_extractor = _to_eval(self.appearance_extractor, half=True)

        # --- M: Motion Extractor (~112 MB) ---
        logger.info(f"Loading M (MotionExtractor)...")
        self.motion_extractor = MotionExtractor(
            backbone='convnextv2_tiny', num_kp=self.num_kp, num_bins=66,
        )
        self.motion_extractor.load_state_dict(_load_sd(paths['M']))
        self.motion_extractor = _to_eval(self.motion_extractor, half=True)

        # --- W: Warping Module (~182 MB) ---
        logger.info(f"Loading W (WarpingNetwork)...")
        self.warping_module = WarpingNetwork(
            num_kp=self.num_kp, block_expansion=64, max_features=512,
            num_down_blocks=2, reshape_channel=32,
            estimate_occlusion_map=True,
            dense_motion_params={
                'block_expansion': 32, 'max_features': 1024,
                'num_blocks': 5, 'reshape_depth': 16, 'compress': 4,
            },
        )
        self.warping_module.load_state_dict(_load_sd(paths['W']))
        self.warping_module = _to_eval(self.warping_module, half=True)

        # --- G: SPADE Decoder (~221 MB) ---
        logger.info(f"Loading G (SPADEDecoder)...")
        self.spade_generator = SPADEDecoder(
            upscale=2, block_expansion=64, max_features=512,
            num_down_blocks=2,
        )
        self.spade_generator.load_state_dict(_load_sd(paths['G']))
        self.spade_generator = _to_eval(self.spade_generator, half=True)

        # channels_last (NHWC) memory format: 20-80% CNN speedup on NVIDIA
        # tensor cores.  Only safe for pure Conv2d networks (4D tensors).
        # W (WarpingNetwork) has Conv3d layers processing 5D feature volumes,
        # so channels_last is NOT applied to W or G.
        if use_fp16:
            try:
                self.appearance_extractor = self.appearance_extractor.to(
                    memory_format=torch.channels_last,
                )
                logger.info("Applied channels_last memory format to F")
            except Exception as e:
                logger.warning(f"channels_last failed for F: {e}")

        # --- S: Stitching Network (~2.3 MB) ---
        logger.info(f"Loading S (StitchingRetargetingNetwork)...")
        ckpt = _load_sd(paths['S'])

        def _strip_ddp(sd):
            return OrderedDict(
                (k.replace('module.', '', 1), v) for k, v in sd.items()
            )

        def _infer_mlp_hidden_sizes(sd):
            """Auto-detect MLP hidden layer sizes from checkpoint weight shapes.

            StitchingRetargetingNetwork stores Linear layers at even indices:
              mlp.0.weight = [h0, input_size]
              mlp.2.weight = [h1, h0]
              mlp.4.weight = [h2, h1]
              mlp.6.weight = [output_size, h2]   (last = output layer)
            Hidden sizes = shape[0] of all but the last Linear layer.
            """
            weight_keys = sorted(
                [k for k in sd if k.endswith('.weight') and k.startswith('mlp.')],
                key=lambda k: int(k.split('.')[1]),
            )
            if len(weight_keys) < 2:
                return None
            # All but the last Linear layer give hidden sizes
            return [sd[k].shape[0] for k in weight_keys[:-1]]

        logger.info(f"Stitching checkpoint keys: {list(ckpt.keys())}")

        # Try each checkpoint key: auto-detect hidden sizes first, then
        # fall back to manual candidates if auto-detection fails.
        stitching_loaded = False
        preferred_keys = ['stitching', 'retarget_shoulder', 'retarget_mouth', 'retarget_eye']
        manual_hidden_candidates = [[256, 128, 64], [128, 128, 64]]

        for key_name in preferred_keys:
            if key_name not in ckpt:
                continue

            sd = ckpt[key_name]
            if isinstance(sd, dict) and 'model_state_dict' in sd:
                sd = sd['model_state_dict']
            sd = _strip_ddp(sd)

            # Auto-detect hidden sizes from weight shapes
            hidden_candidates = []
            auto_hidden = _infer_mlp_hidden_sizes(sd)
            if auto_hidden:
                hidden_candidates.append(auto_hidden)
            hidden_candidates.extend(manual_hidden_candidates)

            for hidden in hidden_candidates:
                try:
                    net = StitchingRetargetingNetwork(
                        input_size=self.num_kp * 3 * 2,   # 126
                        hidden_sizes=hidden,
                        output_size=self.num_kp * 3 + 2,   # 65
                    )
                    net.load_state_dict(sd)
                    self.stitching_net = _to_eval(net, half=True)
                    stitching_loaded = True
                    logger.info(f"Stitching loaded: key='{key_name}', hidden={hidden}"
                                f"{' (auto-detected)' if hidden == auto_hidden else ''}")
                    break
                except Exception as e:
                    logger.debug(f"Stitching key='{key_name}' hidden={hidden} failed: {e}")

            if stitching_loaded:
                break

        if not stitching_loaded:
            self.stitching_net = None
            logger.warning("Stitching network not loaded — will render without stitching")

        logger.info(
            f"All 5 LivePortrait neural modules loaded"
            f" ({'fp16' if use_fp16 else 'fp32'})"
        )

        # Apply torch.compile to per-frame models (W + G)
        self._apply_torch_compile()

    def _apply_torch_compile(self):
        """Apply torch.compile to W and G for per-frame speedup.

        Only compiles W (WarpingNetwork) and G (SPADEDecoder) because they
        run every frame (1500x for 60s video). F, M, S run once or are
        too small to benefit.

        Uses max-autotune-no-cudagraphs: benchmarks CUDA kernels for best
        throughput without CUDA graphs. WarpingNetwork has in-place ops
        (out = out * occlusion_map) that crash with CUDA graphs.
        """
        from config.settings import settings

        if not settings.torch_compile_enabled:
            logger.info("torch.compile disabled by config")
            return

        if self.device != 'cuda':
            logger.info("torch.compile skipped (not on CUDA)")
            return

        # Force no-cudagraphs for W+G (in-place ops in WarpingNetwork crash CUDA graphs)
        compile_mode = "max-autotune-no-cudagraphs"

        try:
            logger.info(
                f"Applying torch.compile to W+G "
                f"(mode={compile_mode}, dynamic=True, backend=inductor)..."
            )
            self.warping_module = torch.compile(
                self.warping_module,
                mode=compile_mode,
                dynamic=True,
                backend="inductor",
            )
            self.spade_generator = torch.compile(
                self.spade_generator,
                mode=compile_mode,
                dynamic=True,
                backend="inductor",
            )
            logger.info("torch.compile applied to W+G")
        except Exception as e:
            logger.warning(f"torch.compile failed (will run uncompiled): {e}")

    def _warmup_compiled_models(self):
        """Run dummy inference through W+G to trigger torch.compile JIT.

        Without this, the first real request pays a 30-60s compilation cost.
        """
        from config.settings import settings
        if not settings.torch_compile_enabled or self.device != 'cuda':
            return

        logger.info("Warming up torch.compile (W+G)...")
        try:
            dtype = torch.float16 if self.device == 'cuda' else torch.float32
            # Warmup with production batch size so max-autotune benchmarks
            # the right kernel configs (batch=1 would optimize wrong shape)
            warmup_bs = settings.lp_render_batch_size
            with torch.inference_mode():
                dummy_f3d = torch.randn(
                    warmup_bs, 32, 16, 64, 64, device=self.device, dtype=dtype,
                )
                dummy_kp = torch.randn(
                    warmup_bs, self.num_kp, 3, device=self.device, dtype=dtype,
                )
                ret = self.warping_module(
                    dummy_f3d, kp_driving=dummy_kp, kp_source=dummy_kp,
                )
                _ = self.spade_generator(feature=ret['out'])
            logger.info(f"torch.compile warmup complete (W+G compiled, batch={warmup_bs})")
        except Exception as e:
            logger.warning(f"torch.compile warmup failed: {e}")

    def _inference_ctx(self):
        """No-op context — models are natively fp16 on CUDA."""
        return contextlib.nullcontext()

    # ------------------------------------------------------------------ #
    #                      Face Detection                                  #
    # ------------------------------------------------------------------ #

    def detect_face(self, image: np.ndarray) -> Optional[dict]:
        """Detect face, return square crop + metadata.

        Uses multi-resolution retry: MediaPipe FaceMesh internally downscales
        to ~192x192 for detection.  In full-body images (1920px) a ~300px face
        becomes ~30px internally — too small to detect.  Retrying on a
        center-upper crop makes the face fill more of the frame.

        Returns:
            dict with bbox, landmarks, aligned_face (256x256 BGR), original_size.
        """
        if self.face_mesh is None:
            return None

        h, w = image.shape[:2]

        # --- Attempt 1: full image (downscaled to max 1280) ---
        result = self._detect_face_in_region(image, h, w, 0, 0)

        # --- Attempt 2: upper-center crop (top 60%, center 80%) ---
        # For full-body images, the face is in the upper portion.
        # Cropping gives MediaPipe a higher face-to-frame ratio.
        if result is None:
            crop_top = 0
            crop_bot = int(h * 0.6)
            crop_left = int(w * 0.1)
            crop_right = int(w * 0.9)
            if crop_bot > 100 and (crop_right - crop_left) > 100:
                logger.info(
                    f"Face not found in full image ({w}x{h}), "
                    f"retrying on upper crop ({crop_right - crop_left}x{crop_bot})"
                )
                cropped = image[crop_top:crop_bot, crop_left:crop_right]
                result = self._detect_face_in_region(
                    cropped, h, w, crop_left, crop_top,
                )

        # --- Attempt 3: center crop (middle 50%) ---
        if result is None:
            crop_top = int(h * 0.1)
            crop_bot = int(h * 0.6)
            crop_left = int(w * 0.15)
            crop_right = int(w * 0.85)
            if crop_bot - crop_top > 100 and (crop_right - crop_left) > 100:
                logger.info("Retrying on center crop")
                cropped = image[crop_top:crop_bot, crop_left:crop_right]
                result = self._detect_face_in_region(
                    cropped, h, w, crop_left, crop_top,
                )

        # --- Attempt 4: head-only crop (top 30%, center 50%) ---
        # For full-body images where face is < 15% of frame. The tight crop
        # combined with _detect_face_in_region's upscaling (< 640px → 640px)
        # makes the face fill most of the detection image.
        if result is None:
            crop_top = 0
            crop_bot = int(h * 0.30)
            crop_left = int(w * 0.25)
            crop_right = int(w * 0.75)
            if crop_bot > 50 and (crop_right - crop_left) > 50:
                logger.info(
                    f"Retrying on head-only crop "
                    f"({crop_right - crop_left}x{crop_bot})"
                )
                cropped = image[crop_top:crop_bot, crop_left:crop_right]
                result = self._detect_face_in_region(
                    cropped, h, w, crop_left, crop_top,
                )

        # --- Attempt 5: upper-third, full width ---
        # Some avatars have the face off-center or at an unexpected position.
        if result is None:
            crop_top = 0
            crop_bot = int(h * 0.40)
            if crop_bot > 50:
                logger.info(f"Retrying on upper-third full-width ({w}x{crop_bot})")
                cropped = image[crop_top:crop_bot, :]
                result = self._detect_face_in_region(
                    cropped, h, w, 0, crop_top,
                )

        # --- Attempt 6: low-confidence retry on head crop ---
        # Last resort: temporarily lower detection threshold to 0.2
        if result is None:
            try:
                import mediapipe as mp
                low_conf_mesh = mp.solutions.face_mesh.FaceMesh(
                    static_image_mode=True,
                    max_num_faces=1,
                    refine_landmarks=True,
                    min_detection_confidence=0.2,
                )
                # Try head crop with lower confidence
                crop_bot = int(h * 0.35)
                crop_left = int(w * 0.2)
                crop_right = int(w * 0.8)
                cropped = image[0:crop_bot, crop_left:crop_right]
                ch, cw = cropped.shape[:2]

                # Upscale small crops for detection
                if max(ch, cw) < 640:
                    s = 640 / max(ch, cw)
                    det_img = cv2.resize(
                        cropped, (int(cw * s), int(ch * s)),
                        interpolation=cv2.INTER_LANCZOS4,
                    )
                else:
                    det_img = cropped

                rgb = cv2.cvtColor(det_img, cv2.COLOR_BGR2RGB)
                mesh_results = low_conf_mesh.process(rgb)
                low_conf_mesh.close()

                if mesh_results.multi_face_landmarks:
                    lm = mesh_results.multi_face_landmarks[0]
                    landmarks = np.array([
                        [p.x * cw + crop_left, p.y * ch + 0, p.z * cw]
                        for p in lm.landmark
                    ])
                    x_min, y_min = landmarks[:, :2].min(axis=0).astype(int)
                    x_max, y_max = landmarks[:, :2].max(axis=0).astype(int)
                    face_size = max(x_max - x_min, y_max - y_min)
                    pad = int(0.8 * face_size)
                    cx, cy = (x_min + x_max) // 2, (y_min + y_max) // 2
                    half = face_size // 2 + pad
                    result = {
                        'bbox': [max(0, cx - half), max(0, cy - half),
                                 min(w, cx + half), min(h, cy + half)],
                        'landmarks': landmarks,
                        'original_size': (h, w),
                    }
                    logger.info("Face detected with low-confidence retry (0.2)")
            except Exception as e:
                logger.debug(f"Low-confidence retry failed: {e}")

        if result is None:
            logger.warning(f"No face detected in image ({w}x{h}) after 6 attempts")
            return None

        # Crop aligned face from the ORIGINAL full image using detected bbox
        x1, y1, x2, y2 = result['bbox']
        face_crop = image[y1:y2, x1:x2]
        result['aligned_face'] = cv2.resize(
            face_crop, (256, 256), interpolation=cv2.INTER_LANCZOS4,
        )
        return result

    def _detect_face_in_region(
        self,
        region: np.ndarray,
        orig_h: int,
        orig_w: int,
        x_offset: int,
        y_offset: int,
    ) -> Optional[dict]:
        """Run MediaPipe FaceMesh on a region and map results to original image coords.

        Args:
            region: BGR image region to detect in.
            orig_h, orig_w: Original full image dimensions.
            x_offset, y_offset: Top-left corner of region in original image.

        Returns:
            dict with bbox, landmarks, original_size — or None.
            (aligned_face is added by detect_face from the full image.)
        """
        rh, rw = region.shape[:2]

        # Scale region for MediaPipe:
        # - Downscale large images (> 1280) to save memory
        # - UPSCALE small crops (< 640) so MediaPipe's internal 192x192
        #   detector sees enough face pixels (critical for full-body crops)
        _DETECT_MAX = 1280
        _DETECT_MIN = 640
        if max(rh, rw) > _DETECT_MAX:
            scale = _DETECT_MAX / max(rh, rw)
            det_img = cv2.resize(
                region, (int(rw * scale), int(rh * scale)),
                interpolation=cv2.INTER_AREA,
            )
        elif max(rh, rw) < _DETECT_MIN:
            scale = _DETECT_MIN / max(rh, rw)
            det_img = cv2.resize(
                region, (int(rw * scale), int(rh * scale)),
                interpolation=cv2.INTER_LANCZOS4,
            )
        else:
            det_img = region

        rgb = cv2.cvtColor(det_img, cv2.COLOR_BGR2RGB)
        results = self.face_mesh.process(rgb)

        if not results.multi_face_landmarks:
            return None

        lm = results.multi_face_landmarks[0]

        # Map normalized landmarks to ORIGINAL full-image coordinates
        # p.x/p.y are [0,1] relative to the detection region
        landmarks = np.array([
            [p.x * rw + x_offset, p.y * rh + y_offset, p.z * rw]
            for p in lm.landmark
        ])

        # Bounding box + 80% padding -> square crop
        x_min, y_min = landmarks[:, :2].min(axis=0).astype(int)
        x_max, y_max = landmarks[:, :2].max(axis=0).astype(int)
        face_size = max(x_max - x_min, y_max - y_min)
        pad = int(0.8 * face_size)
        cx, cy = (x_min + x_max) // 2, (y_min + y_max) // 2
        half = face_size // 2 + pad

        x1 = max(0, cx - half)
        y1 = max(0, cy - half)
        x2 = min(orig_w, cx + half)
        y2 = min(orig_h, cy + half)

        return {
            'bbox': [x1, y1, x2, y2],
            'landmarks': landmarks,
            'original_size': (orig_h, orig_w),
        }

    # ------------------------------------------------------------------ #
    #                Source Feature Extraction (run ONCE)                   #
    # ------------------------------------------------------------------ #

    def extract_source_info(self, source_image: np.ndarray) -> Optional[dict]:
        """Extract 3D appearance features and keypoints from source face.

        Args:
            source_image: Full BGR image (any resolution).

        Returns:
            dict with feature_3d, kp_source, kp_info, face_data — or None.
        """
        if not self.neural_available:
            return None

        face_data = self.detect_face(source_image)
        if face_data is None:
            logger.error("No face detected for LivePortrait source extraction")
            return None

        aligned = face_data['aligned_face']  # 256x256 BGR

        with torch.inference_mode(), self._inference_ctx():
            img_t = self._prepare_source(aligned)

            # F: 3D appearance features [1, 32, 16, 64, 64]
            feature_3d = self.appearance_extractor(img_t)

            # M: keypoints + pose dict
            kp_info = self.motion_extractor(img_t)

        # Store everything in fp32 for stable keypoint manipulation
        feature_3d = feature_3d.float()
        kp_info = {
            k: v.float() if isinstance(v, torch.Tensor) else v
            for k, v in kp_info.items()
        }

        # Refine: 66-bin softmax -> degrees, reshape kp/exp to BxNx3
        self._refine_kp_info(kp_info)

        # Transform source keypoints (rotation + exp + scale + translation)
        kp_source = self._transform_keypoint(kp_info)  # [1, 21, 3]

        logger.info(
            f"Source info extracted: feature_3d={list(feature_3d.shape)}, "
            f"kp_source={list(kp_source.shape)}"
        )

        return {
            'feature_3d': feature_3d,
            'kp_source': kp_source,
            'kp_info': kp_info,
            'face_data': face_data,
        }

    # ------------------------------------------------------------------ #
    #                   Driving Keypoint Generation                        #
    # ------------------------------------------------------------------ #

    def generate_driving_keypoints(
        self,
        audio_energy: np.ndarray,
        num_frames: int,
        fps: int,
        source_kp_info: dict,
    ) -> List[torch.Tensor]:
        """Generate per-frame driving keypoints from audio energy.

        Combines sinusoidal base motion with smooth random micro-movements,
        natural randomized blinks, and audio-modulated head rotation for
        realistic talking-head animation.

        Args:
            audio_energy: Per-frame audio energy array.
            num_frames: Total frames to generate.
            fps: Frame rate.
            source_kp_info: kp_info dict from extract_source_info.

        Returns:
            List of [1, 21, 3] tensors (one per frame).
        """
        from .liveportrait_lib.camera import get_rotation_matrix
        from scipy.ndimage import gaussian_filter1d

        # Resample and normalise audio energy
        if len(audio_energy) != num_frames:
            audio_energy = np.interp(
                np.linspace(0, 1, num_frames),
                np.linspace(0, 1, len(audio_energy)),
                audio_energy,
            )
        e_max = np.max(audio_energy)
        if e_max > 0:
            audio_energy = audio_energy / e_max

        # Source baseline (all fp32)
        pitch_s = source_kp_info['pitch'].clone()   # [1, 1] degrees
        yaw_s   = source_kp_info['yaw'].clone()     # [1, 1]
        roll_s  = source_kp_info['roll'].clone()     # [1, 1]
        t_s     = source_kp_info['t'].clone()        # [1, 3]
        exp_s   = source_kp_info['exp'].clone()      # [1, 21, 3]
        scale_s = source_kp_info['scale'].clone()    # [1, 1]
        kp_c    = source_kp_info['kp'].clone()       # [1, 21, 3] canonical

        # --- Pre-generate smooth micro-movement noise ---
        # Heavy Gaussian filter (3s) eliminates per-frame jitter that causes
        # eye/face twitching. Very low amplitudes keep the face steady.
        sigma_frames = max(1, int(fps * 4.0))  # 4000ms smoothing (slower drift)
        noise_p = gaussian_filter1d(np.random.randn(num_frames), sigma=sigma_frames) * 0.012
        noise_y = gaussian_filter1d(np.random.randn(num_frames), sigma=sigma_frames) * 0.008
        noise_r = gaussian_filter1d(np.random.randn(num_frames), sigma=sigma_frames) * 0.004
        noise_ty = gaussian_filter1d(np.random.randn(num_frames), sigma=sigma_frames) * 0.0001

        # --- Pre-generate randomised blink schedule ---
        # Humans blink 15-20 times per minute (~every 3-4s), more when talking
        duration = num_frames / fps
        blink_times = []
        t_next_blink = np.random.uniform(2.0, 4.0)
        while t_next_blink < duration:
            blink_times.append(t_next_blink)
            t_next_blink += np.random.uniform(5.0, 9.0)  # Every 5-9s (much calmer)
        blink_duration = 0.28  # seconds for one blink (slower = smoother)

        # --- Vectorised: compute all rotation deltas at once ---
        t_arr = np.arange(num_frames, dtype=np.float64) / fps
        energy_arr = audio_energy.astype(np.float64)

        # Smooth audio energy with 200ms Gaussian to prevent sudden jumps
        energy_smooth = gaussian_filter1d(energy_arr, sigma=max(1, int(fps * 0.2)))

        # Modulate: 70% baseline motion + 30% audio-driven (calmer)
        mod_arr = 0.7 + 0.3 * energy_smooth

        # Rotation deltas (degrees): gentle sinusoids + very subtle noise
        # Reduced amplitudes: pitch ±1.5°, yaw ±2°, roll ±0.5° (was 2/2.5/0.8)
        dp_arr = 1.5 * np.sin(2 * np.pi * 0.12 * t_arr) * mod_arr + noise_p
        dy_arr = 2.0 * np.sin(2 * np.pi * 0.08 * t_arr + 0.5) * mod_arr + noise_y
        dr_arr = 0.5 * np.sin(2 * np.pi * 0.06 * t_arr + 1.0) * mod_arr + noise_r

        # Smooth the final rotation curves to remove any remaining jitter
        kp_sigma = max(1, int(fps * 0.12))  # ~120ms = 3 frames at 25fps
        dp_arr = gaussian_filter1d(dp_arr, sigma=kp_sigma)
        dy_arr = gaussian_filter1d(dy_arr, sigma=kp_sigma)
        dr_arr = gaussian_filter1d(dr_arr, sigma=kp_sigma)

        # Translation: very subtle breathing on ty + micro noise
        ty_arr = 0.002 * np.sin(2 * np.pi * 0.13 * t_arr) + noise_ty

        # --- Pre-compute blink curve for all frames ---
        blink_arr = np.zeros(num_frames, dtype=np.float64)
        for bt in blink_times:
            for i in range(num_frames):
                blink_phase = (t_arr[i] - bt) / blink_duration
                if 0.0 <= blink_phase < 1.0:
                    blink_arr[i] = max(blink_arr[i], np.sin(np.pi * blink_phase))
        # Smooth blink curve to prevent abrupt onset/offset
        blink_arr = gaussian_filter1d(blink_arr, sigma=max(1, int(fps * 0.04)))

        driving_kps = []

        for i in range(num_frames):
            pitch_d = pitch_s + dp_arr[i]
            yaw_d   = yaw_s + dy_arr[i]
            roll_d  = roll_s + dr_arr[i]

            R_d = get_rotation_matrix(pitch_d, yaw_d, roll_d)  # [1, 3, 3]

            t_d = t_s.clone()
            t_d[0, 1] += ty_arr[i]

            # Expression: start from source, then add blinks
            exp_d = exp_s.clone()

            # Blink: smooth curve, very subtle amplitude (60% reduction)
            if blink_arr[i] > 0.01:
                exp_d[0, 11:15, 1] -= 0.005 * blink_arr[i]

            # x_d = scale * (kp_canonical @ R + exp) + t
            x_d = torch.matmul(kp_c, R_d) + exp_d
            x_d = x_d * scale_s[..., None]
            x_d[:, :, 0:2] += t_d[:, None, 0:2]

            driving_kps.append(x_d)

        return driving_kps

    # ------------------------------------------------------------------ #
    #                       Neural Rendering                               #
    # ------------------------------------------------------------------ #

    # How much stitching to apply (0 = none, 1 = full).
    # Official LP uses full stitching for cross-identity driving.
    # Our driving starts from source baseline, so minimal stitching needed.
    # 0.10 = just enough to prevent drift, low enough to avoid twitching.
    STITCH_RATIO = 0.10

    def render_frame_neural(
        self,
        feature_3d: torch.Tensor,
        kp_source: torch.Tensor,
        kp_driving: torch.Tensor,
    ) -> np.ndarray:
        """Render one frame: stitch -> warp -> SPADE decode.

        Models are natively fp16 on CUDA. Keypoints arrive in fp32 from
        generate_driving_keypoints (for numerical stability during rotation
        math) and are cast to fp16 here before entering W and G.

        Returns: face image as uint8 BGR numpy array.
        """
        with torch.inference_mode():
            # Partial stitching: preserve most driving motion, apply light correction
            if self.stitching_net is not None:
                kp_stitched = self._stitch(kp_source, kp_driving)
                kp_d = kp_driving + self.STITCH_RATIO * (kp_stitched - kp_driving)
            else:
                kp_d = kp_driving

            # Cast to fp16 for W and G (feature_3d is already fp16 from extract)
            if self.device == 'cuda':
                f3d = feature_3d.half()
                kps = kp_source.half()
                kpd = kp_d.half()
            else:
                f3d, kps, kpd = feature_3d, kp_source, kp_d

            ret = self.warping_module(f3d, kp_driving=kpd, kp_source=kps)
            out = self.spade_generator(feature=ret['out'])  # [1, 3, H, W]

        return self._parse_output(out.float())

    def render_frames_batched(
        self,
        feature_3d: torch.Tensor,
        kp_source: torch.Tensor,
        driving_kps: List[torch.Tensor],
        batch_size: int = 16,
    ) -> List[np.ndarray]:
        """Render multiple frames in batches through W+G.

        Instead of 1500 separate Python-loop calls (each launching
        CUDA kernels individually), we stack keypoints into batches and
        push them through WarpingNetwork + SPADEDecoder together.
        This reduces Python loop overhead and improves GPU utilization.

        Args:
            feature_3d: [1, 32, 16, 64, 64] source features (repeated per batch).
            kp_source: [1, 21, 3] source keypoints (repeated per batch).
            driving_kps: List of [1, 21, 3] driving keypoints (one per frame).
            batch_size: Frames per GPU batch.

        Returns:
            List of rendered face images (uint8 BGR numpy arrays).
        """
        num_frames = len(driving_kps)
        all_faces = []

        with torch.inference_mode():
            for batch_start in range(0, num_frames, batch_size):
                batch_end = min(batch_start + batch_size, num_frames)
                bs = batch_end - batch_start

                # Pad last batch to full batch_size to avoid torch.compile
                # recompilation on new tensor shapes (AUTOTUNE penalty ~2-5 min).
                pad_count = 0
                run_bs = bs
                if bs < batch_size and num_frames > batch_size:
                    pad_count = batch_size - bs
                    run_bs = batch_size

                # Stack driving keypoints: [run_bs, 21, 3]
                kp_batch = torch.cat(
                    driving_kps[batch_start:batch_end], dim=0,
                )  # each is [1,21,3] -> cat -> [bs,21,3]
                if pad_count > 0:
                    kp_batch = torch.cat([kp_batch, kp_batch[-1:].expand(pad_count, -1, -1)], dim=0)

                # Repeat source keypoints and features for batch
                kps_batch = kp_source.expand(run_bs, -1, -1)  # [run_bs, 21, 3]
                f3d_batch = feature_3d.expand(run_bs, -1, -1, -1, -1)  # [run_bs, 32, 16, 64, 64]

                # Stitching (batch-compatible)
                if self.stitching_net is not None:
                    kp_stitched = self._stitch(kps_batch, kp_batch)
                    kp_d = kp_batch + self.STITCH_RATIO * (kp_stitched - kp_batch)
                else:
                    kp_d = kp_batch

                # Cast to fp16 for W and G
                if self.device == 'cuda':
                    f3d = f3d_batch.half()
                    kps = kps_batch.half()
                    kpd = kp_d.half()
                else:
                    f3d, kps, kpd = f3d_batch, kps_batch, kp_d

                # Batched W + G forward
                ret = self.warping_module(f3d, kp_driving=kpd, kp_source=kps)
                out = self.spade_generator(feature=ret['out'])  # [run_bs, 3, H, W]

                # Trim padding before output conversion
                if pad_count > 0:
                    out = out[:bs]

                # Convert batch to numpy: RGB→BGR channel flip on GPU, then bulk transfer
                out_bgr = out[:, [2, 1, 0], :, :]  # RGB -> BGR on GPU
                imgs = (out_bgr.float() * 255).clamp(0, 255).byte().cpu().numpy()
                imgs = imgs.transpose(0, 2, 3, 1)  # [bs, H, W, 3]
                all_faces.extend(list(imgs))

                # Free intermediate GPU tensors (no empty_cache — 141GB VRAM,
                # cache thrashing costs more than fragmentation)
                del kp_batch, kps_batch, f3d_batch, kp_d, ret, out, out_bgr, imgs
                if self.device == 'cuda':
                    del f3d, kps, kpd

                if batch_start % (batch_size * 4) == 0 and batch_start > 0:
                    logger.info(f"  LP batched render: {batch_end}/{num_frames}")

        return all_faces

    def paste_back(
        self,
        rendered_face: np.ndarray,
        full_frame: np.ndarray,
        face_data: dict,
    ) -> np.ndarray:
        """Paste rendered face back into full frame with feathered blending.

        Uses a large elliptical mask with wide Gaussian feathering and
        an optional Poisson blending pass for invisible seams.

        Args:
            rendered_face: Rendered face image (any size, typically 512x512).
            full_frame: Original full-size BGR frame.
            face_data: dict with 'bbox' from detect_face.

        Returns:
            Full-size BGR frame with face composited in.
        """
        x1, y1, x2, y2 = face_data['bbox']
        fw, fh = x2 - x1, y2 - y1
        if fw <= 0 or fh <= 0:
            return full_frame

        resized = cv2.resize(rendered_face, (fw, fh), interpolation=cv2.INTER_LANCZOS4)

        # Build a smooth blending mask using an elliptical gradient that
        # covers the full bbox but tapers smoothly at the edges.  The wide
        # taper (15% of each axis) prevents visible seams around hair, ears,
        # chin, and shoulders.
        ys = np.linspace(-1, 1, fh).reshape(-1, 1)
        xs = np.linspace(-1, 1, fw).reshape(1, -1)
        # Elliptical distance: 0 at centre, 1 at edge
        dist = np.sqrt(xs ** 2 + ys ** 2)
        # Smooth step: fully opaque inside 0.65, fully transparent at 1.0
        inner, outer = 0.60, 1.0
        mask = np.clip((outer - dist) / (outer - inner), 0, 1).astype(np.float32)
        # Heavy Gaussian blur to eliminate any hard contour
        blur_k = max(int(min(fw, fh) * 0.12) | 1, 5)  # ensure odd kernel
        mask = cv2.GaussianBlur(mask, (blur_k, blur_k), sigmaX=min(fw, fh) * 0.10)
        mask = mask[:, :, np.newaxis]

        result = full_frame.copy()

        # Alpha blend — reliable and fast; Poisson clone can introduce
        # unwanted colour shifts on the animated face.
        roi = result[y1:y2, x1:x2].astype(np.float32)
        blended = roi * (1.0 - mask) + resized.astype(np.float32) * mask
        result[y1:y2, x1:x2] = np.clip(blended, 0, 255).astype(np.uint8)

        return result

    def paste_back_batched(
        self,
        rendered_faces: List[np.ndarray],
        full_frame: np.ndarray,
        face_data: dict,
    ) -> List[np.ndarray]:
        """GPU-accelerated batch paste_back: resize + blend all faces at once.

        Instead of 1500 sequential cv2.resize(LANCZOS4) + numpy blend calls,
        this stacks all rendered faces into a GPU tensor, does a single
        F.interpolate + GPU alpha blend, then transfers back.

        Falls back to per-frame paste_back() on failure.

        Args:
            rendered_faces: List of rendered face images (any size, typically 512x512).
            full_frame: Original full-size BGR frame (template for all frames).
            face_data: dict with 'bbox' from detect_face.

        Returns:
            List of full-size BGR frames with faces composited in.
        """
        x1, y1, x2, y2 = face_data['bbox']
        fw, fh = x2 - x1, y2 - y1
        if fw <= 0 or fh <= 0:
            return [full_frame.copy() for _ in rendered_faces]

        try:
            import torch.nn.functional as F

            n = len(rendered_faces)
            device = torch.device(self.device)

            # Build elliptical Gaussian mask ONCE on GPU [1, 1, fh, fw]
            ys = torch.linspace(-1, 1, fh, device=device)
            xs = torch.linspace(-1, 1, fw, device=device)
            grid_y, grid_x = torch.meshgrid(ys, xs, indexing='ij')
            dist = torch.sqrt(grid_x ** 2 + grid_y ** 2)
            inner, outer = 0.60, 1.0
            mask = ((outer - dist) / (outer - inner)).clamp(0, 1)
            # Gaussian blur via avg_pool approximation (3 passes of box blur)
            blur_k = max(int(min(fw, fh) * 0.12) | 1, 5)
            pad_size = blur_k // 2
            mask_4d = mask.unsqueeze(0).unsqueeze(0).float()  # [1,1,fh,fw]
            for _ in range(3):
                mask_4d = F.avg_pool2d(
                    F.pad(mask_4d, [pad_size] * 4, mode='replicate'),
                    kernel_size=blur_k, stride=1,
                )
            mask_3ch = mask_4d.expand(1, 3, -1, -1)  # [1, 3, fh, fw]
            inv_mask_3ch = 1.0 - mask_3ch

            # Prepare ROI from template frame (shared across all batches)
            roi_bgr = full_frame[y1:y2, x1:x2]  # [fh, fw, 3]
            roi_rgb = cv2.cvtColor(roi_bgr, cv2.COLOR_BGR2RGB)
            roi_t = torch.from_numpy(
                roi_rgb.transpose(2, 0, 1)
            ).float().unsqueeze(0).to(device)  # [1, 3, fh, fw]

            # Pre-allocate ALL result frames at once via np.tile (single memcpy)
            # instead of 1500x template.copy() which is extremely expensive at 960px+.
            all_results = np.tile(full_frame, (n, 1, 1, 1))  # [N, H, W, 3]

            # Process in chunks to limit GPU VRAM
            paste_batch = min(512, n)

            for chunk_start in range(0, n, paste_batch):
                chunk_end = min(chunk_start + paste_batch, n)
                chunk_faces = rendered_faces[chunk_start:chunk_end]
                bs = len(chunk_faces)

                # Stack chunk faces -> GPU tensor (BGR, transpose on CPU then flip channels on GPU)
                face_np = np.stack([f.transpose(2, 0, 1) for f in chunk_faces])  # [bs, 3, H, W] BGR
                faces_batch = torch.from_numpy(face_np).float().to(device)
                # BGR -> RGB channel flip on GPU (avoids per-frame cv2.cvtColor on CPU)
                faces_batch = faces_batch[:, [2, 1, 0], :, :]

                # GPU resize: [bs, 3, H, W] -> [bs, 3, fh, fw]
                resized_batch = F.interpolate(
                    faces_batch, size=(fh, fw), mode='bicubic', align_corners=False,
                ).clamp(0, 255)

                # GPU alpha blend: result = roi * (1-mask) + resized * mask
                blended_batch = roi_t * inv_mask_3ch + resized_batch * mask_3ch

                # RGB -> BGR channel flip on GPU, then transfer once
                blended_batch = blended_batch[:, [2, 1, 0], :, :]
                blended_np = blended_batch.clamp(0, 255).byte().cpu().numpy()

                # Write ROI directly — already BGR, just transpose to HWC
                all_results[chunk_start:chunk_end, y1:y2, x1:x2] = blended_np.transpose(0, 2, 3, 1)

                del face_np, faces_batch, resized_batch, blended_batch, blended_np

            logger.info(f"GPU paste_back_batched: {n} frames composited")
            return list(all_results)

        except Exception as e:
            logger.warning(f"GPU paste_back_batched failed: {e}, falling back to per-frame")
            return [
                self.paste_back(face, full_frame, face_data)
                for face in rendered_faces
            ]

    # ------------------------------------------------------------------ #
    #                       Internal Helpers                                #
    # ------------------------------------------------------------------ #

    def _prepare_source(self, face_bgr: np.ndarray) -> torch.Tensor:
        """BGR uint8 [H,W,3] -> fp16 [1,3,H,W] RGB [0,1] on device."""
        rgb = cv2.cvtColor(face_bgr, cv2.COLOR_BGR2RGB)
        x = rgb[np.newaxis].astype(np.float32) / 255.0
        x = np.clip(x, 0, 1)
        x = torch.from_numpy(x).permute(0, 3, 1, 2)  # [1,H,W,3] -> [1,3,H,W]
        x = x.to(self.device)
        if self.device == 'cuda':
            x = x.half()
        return x

    def _parse_output(self, out: torch.Tensor) -> np.ndarray:
        """[1,3,H,W] float [0,1] -> uint8 BGR [H,W,3]."""
        img = out.data.cpu().numpy().transpose(0, 2, 3, 1)  # [1,H,W,3]
        img = np.clip(img * 255, 0, 255).astype(np.uint8)
        return cv2.cvtColor(img[0], cv2.COLOR_RGB2BGR)

    def _refine_kp_info(self, kp_info: dict):
        """Convert 66-bin predictions to degrees, reshape kp/exp to BxNx3."""
        from .liveportrait_lib.camera import headpose_pred_to_degree

        bs = kp_info['kp'].shape[0]
        kp_info['pitch'] = headpose_pred_to_degree(kp_info['pitch'])[:, None]  # [B,1]
        kp_info['yaw']   = headpose_pred_to_degree(kp_info['yaw'])[:, None]
        kp_info['roll']  = headpose_pred_to_degree(kp_info['roll'])[:, None]
        kp_info['kp']    = kp_info['kp'].reshape(bs, -1, 3)   # [B, N, 3]
        kp_info['exp']   = kp_info['exp'].reshape(bs, -1, 3)   # [B, N, 3]

    def _transform_keypoint(self, kp_info: dict) -> torch.Tensor:
        """Apply rotation + expression + scale + translation to canonical keypoints.

        Implements Eqn.2: x = s * (kp @ R + exp) + t
        Returns: [B, num_kp, 3]
        """
        from .liveportrait_lib.camera import headpose_pred_to_degree, get_rotation_matrix

        kp    = kp_info['kp']       # [B, N, 3] canonical
        bs    = kp.shape[0]
        num_kp = kp.shape[1]

        # headpose_pred_to_degree is no-op here (already refined)
        pitch = headpose_pred_to_degree(kp_info['pitch'])
        yaw   = headpose_pred_to_degree(kp_info['yaw'])
        roll  = headpose_pred_to_degree(kp_info['roll'])
        rot   = get_rotation_matrix(pitch, yaw, roll)   # [B, 3, 3]

        exp   = kp_info['exp']     # [B, N, 3]
        scale = kp_info['scale']   # [B, 1]
        t     = kp_info['t']       # [B, 3]

        kp_t = kp.view(bs, num_kp, 3) @ rot + exp.view(bs, num_kp, 3)
        kp_t = kp_t * scale[..., None]           # [B,k,3] * [B,1,1]
        kp_t[:, :, 0:2] += t[:, None, 0:2]       # only tx, ty
        return kp_t

    def _stitch(
        self,
        kp_source: torch.Tensor,
        kp_driving: torch.Tensor,
    ) -> torch.Tensor:
        """Apply stitching network: align driving keypoints with source face.

        Keypoints arrive in fp32 (for rotation math stability) but the
        stitching net is fp16 on CUDA. Cast input → fp16 for the forward
        pass, then cast output back to fp32.
        """
        bs     = kp_source.shape[0]
        num_kp = kp_source.shape[1]

        feat = torch.cat([
            kp_source.view(bs, -1),
            kp_driving.view(bs, -1),
        ], dim=1)  # [B, 126]

        # Match stitching net dtype (fp16 on CUDA)
        net_dtype = next(self.stitching_net.parameters()).dtype
        delta = self.stitching_net(feat.to(net_dtype)).float()  # [B, 65]

        delta_exp   = delta[:, :num_kp * 3].view(bs, num_kp, 3)
        delta_tx_ty = delta[:, num_kp * 3:num_kp * 3 + 2].view(bs, 1, 2)

        kp_out = kp_driving.clone()
        kp_out += delta_exp
        kp_out[:, :, :2] += delta_tx_ty
        return kp_out

    # ------------------------------------------------------------------ #
    #                Legacy interface (procedural fallback)                 #
    # ------------------------------------------------------------------ #

    def generate_motion_sequence(
        self,
        audio_features: np.ndarray,
        num_frames: int,
        fps: int = 25,
    ) -> np.ndarray:
        """Legacy procedural motion (used by _apply_head_motion fallback)."""
        motion_dim = 69
        motion_seq = np.zeros((num_frames, motion_dim))

        if len(audio_features.shape) > 1:
            energy = np.mean(np.abs(audio_features), axis=-1)
        else:
            energy = np.abs(audio_features)

        if len(energy) != num_frames:
            energy = np.interp(
                np.linspace(0, 1, num_frames),
                np.linspace(0, 1, len(energy)),
                energy,
            )
        e_max = np.max(energy)
        if e_max > 0:
            energy = energy / e_max

        for i in range(num_frames):
            t = i / fps
            motion_seq[i, 0] = 0.03 * np.sin(2 * np.pi * 0.15 * t)
            motion_seq[i, 1] = 0.02 * np.sin(2 * np.pi * 0.10 * t + 0.5)
            motion_seq[i, 2] = 0.01 * np.sin(2 * np.pi * 0.08 * t + 1.0)
            motion_seq[i, 3] = 0.002 * np.sin(2 * np.pi * 0.2 * t)
            motion_seq[i, 4] = 0.003 * np.sin(2 * np.pi * 0.15 * t)
            e = energy[i]
            motion_seq[i, 6] = e * 0.4
            motion_seq[i, 7] = e * 0.3
            motion_seq[i, 8] = e * 0.2
            blink_period = 3.5 + 0.5 * np.sin(t * 0.3)
            blink_phase = (t % blink_period) / blink_period
            if blink_phase > 0.95:
                blink_val = 1.0 - (blink_phase - 0.95) / 0.05
            elif blink_phase > 0.9:
                blink_val = (blink_phase - 0.9) / 0.05
            else:
                blink_val = 0.0
            motion_seq[i, 30] = blink_val
            motion_seq[i, 31] = blink_val

        return motion_seq
