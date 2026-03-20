"""
MuseTalk Service - Neural lip-sync generation using MuseTalk v1.5.

Architecture (single-step latent inpainting, NOT iterative diffusion):
  face → VAE encode → masked latents (8ch)
  audio → Whisper encoder → positional encoding → audio_emb
  UNet(latents, timestep=0, audio_emb) → pred_latents (4ch)
  pred_latents → VAE decode → generated face (256x256)
  generated face + face_parse mask → blend onto original frame

Falls back to procedural lip sync if neural models fail to load.
"""
import numpy as np
import cv2
from pathlib import Path
from typing import List, Optional
from loguru import logger

try:
    import torch
    TORCH_AVAILABLE = True
except ImportError:
    TORCH_AVAILABLE = False
    logger.warning("PyTorch not available - MuseTalk will not work")


class MuseTalkService:
    """MuseTalk v1.5 lip-sync service.

    Public interface (called by video_composer.py):
    - audio_to_mel_chunks(audio_data, sample_rate, fps) → mel chunks (numpy)
    - generate_lip_frames(source_face, mel_chunks) → list of BGR frames
    """

    def __init__(self, model_path: str = "./models/musetalk"):
        self.model_path = Path(model_path)
        self.device = "cuda" if TORCH_AVAILABLE and torch.cuda.is_available() else "cpu"
        self.use_float16 = self.device == "cuda"
        self.weight_dtype = torch.float16 if self.use_float16 else torch.float32

        # Neural models (loaded in load_models)
        self.vae = None
        self.unet = None
        self.audio_processor = None
        self.whisper_model = None
        self.face_parsing = None
        self.preprocessor = None

        # State
        self.is_loaded = False
        self.neural_available = False
        self._whisper_chunks = None  # Stored between audio_to_mel_chunks and generate_lip_frames

        # Procedural fallback params
        self.mel_step_size = 16
        self.lip_region_size = 96

        logger.info(f"MuseTalk service initialized (device: {self.device})")

    async def load_models(self):
        """Load all MuseTalk models."""
        if self.is_loaded:
            return

        # Always load MediaPipe preprocessor (used by both neural and procedural)
        try:
            from .musetalk_lib.preprocessing import FacePreprocessor
            self.preprocessor = FacePreprocessor()
            logger.info("MediaPipe face preprocessor loaded")
        except Exception as e:
            logger.warning(f"Face preprocessor not loaded: {e}")

        # Try loading neural models
        try:
            await self._load_neural_models()
            self._warmup_compiled_models()
            self.neural_available = True
            logger.info("MuseTalk neural models loaded successfully")
        except Exception as e:
            self.neural_available = False
            logger.warning(
                f"Neural MuseTalk models not available ({e}). "
                "Will use procedural lip sync as fallback."
            )

        # Load face mesh for procedural fallback
        if not self.neural_available:
            await self._load_face_mesh()

        self.is_loaded = True

    async def _load_neural_models(self):
        """Load VAE, UNet, Whisper, and face parsing models."""
        if not TORCH_AVAILABLE:
            raise RuntimeError("PyTorch not available")

        from .musetalk_lib.vae import VAE
        from .musetalk_lib.unet import UNet
        from .musetalk_lib.audio_processor import AudioProcessor
        from .musetalk_lib.face_parsing import FaceParsing

        model_dir = self.model_path

        # Check all required model files exist
        required_files = [
            model_dir / "sd-vae-ft-mse" / "config.json",
            model_dir / "musetalkV15" / "musetalk.json",
            model_dir / "musetalkV15" / "unet.pth",
            model_dir / "whisper" / "config.json",
            model_dir / "face-parse-bisent" / "79999_iter.pth",
            model_dir / "face-parse-bisent" / "resnet18-5c106cde.pth",
        ]
        missing = [f for f in required_files if not f.exists()]
        if missing:
            raise FileNotFoundError(
                f"Missing model files: {[str(f) for f in missing]}. "
                "Run: python scripts/download_models.py"
            )

        # Load VAE (sd-vae-ft-mse)
        logger.info("Loading VAE (sd-vae-ft-mse)...")
        self.vae = VAE(
            model_path=model_dir / "sd-vae-ft-mse",
            use_float16=self.use_float16,
            device=torch.device(self.device),
        )

        # Load UNet (MuseTalk v1.5)
        logger.info("Loading UNet (MuseTalk v1.5)...")
        self.unet = UNet(
            unet_config=model_dir / "musetalkV15" / "musetalk.json",
            model_path=model_dir / "musetalkV15" / "unet.pth",
            use_float16=self.use_float16,
            device=torch.device(self.device),
        )

        # Load AudioProcessor (feature extractor)
        logger.info("Loading AudioProcessor (Whisper feature extractor)...")
        self.audio_processor = AudioProcessor(
            feature_extractor_path=model_dir / "whisper",
        )

        # Load Whisper model (encoder for audio embeddings)
        logger.info("Loading Whisper-tiny encoder...")
        from transformers import WhisperModel
        self.whisper_model = WhisperModel.from_pretrained(
            str(model_dir / "whisper"),
        )
        self.whisper_model.to(self.device)
        if self.use_float16:
            self.whisper_model = self.whisper_model.half()
        self.whisper_model.eval()

        # Load face parsing (BiSeNet)
        logger.info("Loading face parsing (BiSeNet)...")
        self.face_parsing = FaceParsing(
            bisenet_path=str(model_dir / "face-parse-bisent" / "79999_iter.pth"),
            resnet_path=str(model_dir / "face-parse-bisent" / "resnet18-5c106cde.pth"),
            device=torch.device(self.device),
        )

        # Apply torch.compile to UNet for faster single-step inference
        self._apply_torch_compile()

        logger.info("All MuseTalk neural models loaded")

    def _apply_torch_compile(self):
        """Apply torch.compile to UNet model + positional encoding.

        Uses mode from settings.torch_compile_mode (default: max-autotune).
        max-autotune benchmarks CUDA kernels + enables CUDA graphs internally
        for best throughput on the 6 UNet batches per 60s video.
        """
        from config.settings import settings

        if not settings.torch_compile_enabled:
            logger.info("torch.compile disabled by config")
            return

        if self.device != 'cuda':
            logger.info("torch.compile skipped (not on CUDA)")
            return

        # Suppress noisy sympy pow_by_natural warnings from shape analysis
        import warnings
        warnings.filterwarnings("ignore", message=".*pow_by_natural.*")
        warnings.filterwarnings("ignore", message=".*Preheat.*")

        compile_mode = settings.torch_compile_mode

        try:
            logger.info(
                f"Applying torch.compile to MuseTalk UNet "
                f"(mode={compile_mode}, dynamic=True, backend=inductor)..."
            )
            self.unet.model = torch.compile(
                self.unet.model,
                mode=compile_mode,
                dynamic=True,
                backend="inductor",
            )
            self.unet.pe = torch.compile(
                self.unet.pe,
                mode=compile_mode,
                dynamic=True,
                backend="inductor",
            )
            logger.info("torch.compile applied to MuseTalk UNet + PE")
        except Exception as e:
            logger.warning(f"torch.compile failed (will run uncompiled): {e}")

    def _warmup_compiled_models(self):
        """Run dummy inference through UNet to trigger torch.compile JIT.

        Without this, the first real request pays a ~2 min compilation cost.

        IMPORTANT: Must mirror real inference tensor creation patterns exactly.
        Real code uses `latent_input.repeat(bs, 1, 1, 1)` which creates
        non-contiguous tensors with different strides than `torch.randn()`.
        torch.compile(dynamic=True) re-specializes on new stride patterns,
        so using randn here would cause a ~97s recompilation on the first
        real request — defeating the purpose of warmup.
        """
        from config.settings import settings
        if not settings.torch_compile_enabled or self.device != 'cuda':
            return

        # Suppress warnings during warmup compilation
        import warnings
        warnings.filterwarnings("ignore", message=".*pow_by_natural.*")
        warnings.filterwarnings("ignore", message=".*Preheat.*")

        warmup_bs = settings.musetalk_batch_size
        logger.info(f"Warming up torch.compile (MuseTalk UNet, batch={warmup_bs})...")
        try:
            with torch.inference_mode():
                # Mirror real inference: single latent → .repeat(bs, ...)
                # This creates the same stride pattern that generate_lip_frames uses.
                single_latent = torch.randn(
                    1, 8, 32, 32,
                    device=self.device, dtype=self.weight_dtype,
                )
                dummy_latents = single_latent.repeat(warmup_bs, 1, 1, 1)

                # Audio: [bs, 50, 384] → PE → [bs, 50, 384]
                dummy_audio = torch.randn(
                    warmup_bs, 50, 384,
                    device=self.device, dtype=self.weight_dtype,
                )
                dummy_audio = self.unet.pe(dummy_audio)

                # First pass: compiles for .repeat() stride pattern at full batch
                _ = self.unet.model(
                    dummy_latents,
                    timestep=0,
                    encoder_hidden_states=dummy_audio,
                ).sample

                del dummy_latents, dummy_audio

            logger.info(f"torch.compile warmup complete (MuseTalk UNet, batch={warmup_bs})")
        except Exception as e:
            logger.warning(f"torch.compile warmup failed: {e}")

    async def _load_face_mesh(self):
        """Load MediaPipe face mesh for procedural fallback."""
        try:
            import mediapipe as mp
            self.face_mesh = mp.solutions.face_mesh.FaceMesh(
                static_image_mode=False,
                max_num_faces=1,
                refine_landmarks=True,
                min_detection_confidence=0.5,
            )
            logger.info("Face mesh loaded (procedural fallback)")
        except Exception as e:
            logger.warning(f"Face mesh not loaded: {e}")
            self.face_mesh = None

    def audio_to_mel_chunks(
        self, audio_data: np.ndarray, sample_rate: int = 16000, fps: int = 25,
    ) -> np.ndarray:
        """Extract audio features for lip sync.

        When neural models are available, also computes and stores Whisper
        embeddings internally for use in generate_lip_frames().

        Always returns mel spectrograms (numpy array) for interface
        compatibility — video_composer.py uses these for audio_energy.

        Args:
            audio_data: Raw audio waveform (mono, float32)
            sample_rate: Audio sample rate
            fps: Video frame rate

        Returns:
            Array of mel chunks, shape (num_frames, mel_bands, mel_step_size)
        """
        # Compute Whisper embeddings if neural models are available
        if self.neural_available and self.audio_processor is not None:
            try:
                features, audio_length = self.audio_processor.get_audio_feature_from_array(
                    audio_data, sample_rate, weight_dtype=self.weight_dtype,
                )
                with torch.inference_mode():
                    self._whisper_chunks = self.audio_processor.get_whisper_chunk(
                        features,
                        self.device,
                        self.weight_dtype,
                        self.whisper_model,
                        audio_length,
                        fps,
                    )
                logger.info(
                    f"Whisper embeddings extracted: {self._whisper_chunks.shape}"
                )
            except Exception as e:
                logger.error(f"Whisper feature extraction failed: {e}")
                self._whisper_chunks = None

        # Always return mel spectrograms for audio_energy computation
        return self._compute_mel_spectrograms(audio_data, sample_rate, fps)

    def _compute_mel_spectrograms(
        self, audio_data: np.ndarray, sample_rate: int, fps: int,
    ) -> np.ndarray:
        """Compute mel spectrograms for audio energy (interface compatibility)."""
        try:
            import librosa
        except ImportError:
            logger.error("librosa required for audio processing")
            raise

        mel = librosa.feature.melspectrogram(
            y=audio_data, sr=sample_rate,
            n_fft=1024, hop_length=256, n_mels=80,
            fmin=55, fmax=7600,
        )
        mel = librosa.power_to_db(mel, ref=np.max)
        mel = (mel - mel.min()) / (mel.max() - mel.min() + 1e-8)

        duration = len(audio_data) / sample_rate
        num_frames = int(duration * fps)
        mel_frames = mel.shape[1]

        chunks = []
        for i in range(num_frames):
            mel_idx = int(i * mel_frames / num_frames)
            start = max(0, mel_idx - self.mel_step_size // 2)
            end = start + self.mel_step_size
            if end > mel_frames:
                end = mel_frames
                start = max(0, end - self.mel_step_size)
            chunk = mel[:, start:end]
            if chunk.shape[1] < self.mel_step_size:
                padding = np.zeros((80, self.mel_step_size - chunk.shape[1]))
                chunk = np.concatenate([chunk, padding], axis=1)
            chunks.append(chunk)

        return np.array(chunks, dtype=np.float32)

    def generate_lip_frames(
        self, source_face: np.ndarray, mel_chunks: np.ndarray,
        background_frames: Optional[List[np.ndarray]] = None,
        face_box: Optional[tuple] = None,
    ) -> List[np.ndarray]:
        """Generate lip-synced frames.

        Uses neural inference if Whisper embeddings are available,
        otherwise falls back to procedural lip sync.

        Args:
            source_face: Reference face image (BGR)
            mel_chunks: Mel spectrogram chunks (num_frames, 80, mel_step_size)
            background_frames: Optional list of frames to blend lips onto instead
                of the static source_face. Used when LivePortrait renders animated
                frames first and MuseTalk blends lips onto those.
            face_box: Optional (x1, y1, x2, y2) bounding box from LivePortrait's
                face detection. When provided, skips MuseTalk's own face detection
                (which can fail on full-body images).

        Returns:
            List of lip-synced face frames
        """
        if (
            self.neural_available
            and self._whisper_chunks is not None
            and self.vae is not None
            and self.unet is not None
        ):
            try:
                frames = self._generate_neural(
                    source_face, background_frames=background_frames,
                    face_box=face_box,
                )
                logger.info(f"Neural lip sync: {len(frames)} frames generated")
                return frames
            except Exception as e:
                import traceback
                logger.error(f"Neural inference failed, falling back to procedural: {e}\n{traceback.format_exc()}")

        return self._generate_procedural(source_face, mel_chunks, background_frames=background_frames)

    def _generate_neural(
        self, source_face: np.ndarray,
        background_frames: Optional[List[np.ndarray]] = None,
        face_box: Optional[tuple] = None,
    ) -> List[np.ndarray]:
        """Generate frames using MuseTalk v1.5 neural inference.

        Args:
            source_face: Reference face image for VAE encoding and face detection.
            background_frames: If provided, blend generated lips onto these frames
                instead of the static source_face. Typically LivePortrait-rendered
                frames with head animation already applied.
            face_box: Optional (x1, y1, x2, y2) from LivePortrait's face detection.
                Skips MuseTalk's own detection when provided.
        """
        from .musetalk_lib.blending import blend_faces_batched, get_image_prepare_material

        whisper_chunks = self._whisper_chunks
        self._whisper_chunks = None  # Clear stored data
        num_frames = whisper_chunks.shape[0]

        # Use LP's face box if provided, otherwise detect with MuseTalk's preprocessor
        if face_box is not None:
            face_box = tuple(face_box)
            logger.info(f"Using LivePortrait face box: {face_box}")
        else:
            face_box = self.preprocessor.detect_face(source_face)
            logger.info(f"MuseTalk detected face box: {face_box}")

        # Prepare blending mask (computed once from clean source)
        mask_array, crop_box = get_image_prepare_material(
            source_face, face_box, fp=self.face_parsing,
        )

        # Crop face to 256x256 for VAE (always from clean source)
        x, y, x1, y1 = face_box
        face_crop = source_face[y:y1, x:x1]
        face_crop = cv2.resize(face_crop, (256, 256), interpolation=cv2.INTER_LANCZOS4)

        # Encode face ONCE (same reference for all frames)
        latent_input = self.vae.get_latents_for_unet(face_crop)  # [1, 8, 32, 32]

        from config.settings import settings as _mt_settings
        all_generated_faces = []
        batch_size = _mt_settings.musetalk_batch_size

        with torch.inference_mode():
            for batch_start in range(0, num_frames, batch_size):
                batch_end = min(batch_start + batch_size, num_frames)
                bs = batch_end - batch_start

                # Pad last batch to full batch_size to avoid torch.compile
                # recompilation (~3 min penalty) on the smaller shape.
                pad_count = 0
                run_bs = bs
                if bs < batch_size and num_frames > batch_size:
                    pad_count = batch_size - bs
                    run_bs = batch_size

                # Repeat latent input for batch
                latent_batch = latent_input.repeat(run_bs, 1, 1, 1)  # [run_bs, 8, 32, 32]

                # Get audio embeddings + positional encoding
                audio_batch = whisper_chunks[batch_start:batch_end]  # [bs, 50, 384]
                if pad_count > 0:
                    # Repeat last chunk to fill the padded slots
                    pad = audio_batch[-1:].expand(pad_count, -1, -1)
                    audio_batch = torch.cat([audio_batch, pad], dim=0)
                audio_batch = self.unet.pe(audio_batch)

                # UNet single-step inference (timestep=0)
                pred_latents = self.unet.model(
                    latent_batch.to(dtype=self.weight_dtype, device=self.device),
                    timestep=0,
                    encoder_hidden_states=audio_batch.to(
                        dtype=self.weight_dtype, device=self.device,
                    ),
                ).sample  # [run_bs, 4, 32, 32]

                # Trim padding before decode
                if pad_count > 0:
                    pred_latents = pred_latents[:bs]

                # Decode entire batch at once (vs per-frame loop)
                generated_batch = self.vae.decode_latents(
                    pred_latents
                )  # [bs, 256, 256, 3] BGR

                # Collect generated faces for batched blending after GPU work
                all_generated_faces.extend(list(generated_batch))

                # Free GPU memory between batches
                del latent_batch, audio_batch, pred_latents, generated_batch

                if batch_start % (batch_size * 2) == 0:
                    logger.info(
                        f"Neural lip sync: {batch_end}/{num_frames} frames"
                    )

        # Batched numpy blending (replaces per-frame PIL get_image_blending)
        bg_frames = background_frames if background_frames else [source_face] * num_frames
        logger.info(f"Blending {len(all_generated_faces)} faces (batched numpy)...")
        frames = blend_faces_batched(
            bg_frames, all_generated_faces, face_box, mask_array, crop_box,
        )

        return frames

    def _generate_procedural(
        self, source_face: np.ndarray, mel_chunks: np.ndarray,
        background_frames: Optional[List[np.ndarray]] = None,
    ) -> List[np.ndarray]:
        """Procedural lip sync fallback (audio-energy-based mouth stretching).

        When background_frames (e.g. LivePortrait-rendered) are provided,
        blends lips onto those instead of the static source_face, so head
        animation is preserved even when neural lip-sync fails.
        """
        logger.info("Using procedural lip sync (neural models not available)")

        ref_lip, lip_meta = self._extract_lip_region(source_face)
        bbox = lip_meta["bbox"]
        frames = []

        for i, mel_chunk in enumerate(mel_chunks):
            # Use LP-rendered frame as base if available, else static source
            if background_frames and i < len(background_frames):
                frame = background_frames[i].copy()
            else:
                frame = source_face.copy()
            energy = float(np.mean(mel_chunk))

            lip_region = ref_lip.copy()
            h, w = lip_region.shape[:2]

            stretch_factor = 1.0 + energy * 1.2  # Strong visible mouth opening
            new_h = int(h * stretch_factor)
            stretched = cv2.resize(lip_region, (w, new_h))

            y_offset = (new_h - h) // 2
            cropped = stretched[y_offset : y_offset + h, :w]

            if cropped.shape[0] != h or cropped.shape[1] != w:
                cropped = cv2.resize(cropped, (w, h))

            lip_w = bbox[2] - bbox[0]
            lip_h = bbox[3] - bbox[1]
            if lip_w > 0 and lip_h > 0:
                resized_lip = cv2.resize(cropped, (lip_w, lip_h))

                mask = np.zeros((lip_h, lip_w), dtype=np.float32)
                cv2.ellipse(
                    mask,
                    (lip_w // 2, lip_h // 2),
                    (lip_w // 2 - 2, lip_h // 2 - 2),
                    0, 0, 360, 1.0, -1,
                )
                mask = cv2.GaussianBlur(mask, (7, 7), 3)
                mask = mask[:, :, np.newaxis]

                roi = frame[bbox[1] : bbox[3], bbox[0] : bbox[2]]
                if roi.shape[:2] == resized_lip.shape[:2]:
                    blended = (roi * (1 - mask) + resized_lip * mask).astype(np.uint8)
                    frame[bbox[1] : bbox[3], bbox[0] : bbox[2]] = blended

            frames.append(frame)

        return frames

    def _extract_lip_region(self, image: np.ndarray):
        """Extract lip region using MediaPipe or fallback."""
        h, w = image.shape[:2]

        if hasattr(self, "face_mesh") and self.face_mesh is not None:
            rgb = cv2.cvtColor(image, cv2.COLOR_BGR2RGB)
            results = self.face_mesh.process(rgb)

            if results.multi_face_landmarks:
                landmarks = results.multi_face_landmarks[0]
                lip_indices = [
                    61, 146, 91, 181, 84, 17, 314, 405, 321, 375, 291,
                    78, 191, 80, 81, 82, 13, 312, 311, 310, 415, 308,
                ]
                lip_points = np.array([
                    [int(landmarks.landmark[idx].x * w),
                     int(landmarks.landmark[idx].y * h)]
                    for idx in lip_indices
                ])

                x_min = max(0, np.min(lip_points[:, 0]) - 20)
                y_min = max(0, np.min(lip_points[:, 1]) - 15)
                x_max = min(w, np.max(lip_points[:, 0]) + 20)
                y_max = min(h, np.max(lip_points[:, 1]) + 15)

                lip_crop = image[y_min:y_max, x_min:x_max]
                lip_crop = cv2.resize(
                    lip_crop, (self.lip_region_size, self.lip_region_size),
                )
                return lip_crop, {
                    "bbox": [int(x_min), int(y_min), int(x_max), int(y_max)],
                    "center": (int((x_min + x_max) // 2), int((y_min + y_max) // 2)),
                }

        # Fallback: center-lower region
        lip_y = int(h * 0.6)
        lip_x = int(w * 0.35)
        lip_w = int(w * 0.3)
        lip_h = int(h * 0.2)
        lip_crop = image[lip_y : lip_y + lip_h, lip_x : lip_x + lip_w]
        lip_crop = cv2.resize(
            lip_crop, (self.lip_region_size, self.lip_region_size),
        )
        return lip_crop, {
            "bbox": [lip_x, lip_y, lip_x + lip_w, lip_y + lip_h],
            "center": (lip_x + lip_w // 2, lip_y + lip_h // 2),
        }
