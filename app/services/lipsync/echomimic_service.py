"""
EchoMimicV3 Flash Pro Service — single image + audio → full-body talking video.

Wraps the vendored echomimic_lib (from antgroup/echomimic_v3, Apache 2.0) into
an async-friendly service matching the project's LivePortrait/MuseTalk pattern.

Key features:
- Full-body animation (face, hands, body) from a single reference image + audio
- 8 inference steps with FlowUniPC sampler (fast)
- Long-video chunking with overlap blending for >81 frames
- ~12GB VRAM on bfloat16
"""
import asyncio
import gc
import os
import traceback
from typing import List, Optional

import cv2
import numpy as np
import torch
from loguru import logger
from PIL import Image


class EchoMimicV3Service:
    """EchoMimicV3 Flash Pro — single image + audio → full body video."""

    def __init__(self, model_path: str = "./models/echomimic"):
        self.model_path = model_path
        self.device = "cuda" if torch.cuda.is_available() else "cpu"
        self.weight_dtype = torch.bfloat16
        self.pipeline = None
        self.audio_encoder = None
        self.wav2vec_extractor = None
        self.is_loaded = False
        self.neural_available = False

    async def load_models(self):
        """Load all EchoMimicV3 components at startup.

        Model directory layout (HF repos use flat structure):
            {model_path}/
            ├── Wan2.1-Fun-V1.1-1.3B-InP/   (backbone — flat layout from HuggingFace)
            │   ├── config.json              (transformer config)
            │   ├── diffusion_pytorch_model.safetensors  (transformer weights, 3.1 GB)
            │   ├── Wan2.1_VAE.pth           (VAE weights, 508 MB)
            │   ├── models_t5_umt5-xxl-enc-bf16.pth      (text encoder, 11.4 GB)
            │   ├── models_clip_open-clip-xlm-roberta-large-vit-huge-14.pth  (CLIP, 4.8 GB)
            │   └── google/umt5-xxl/         (tokenizer)
            ├── EchoMimicV3/
            │   └── echomimicv3-flash-pro/
            │       └── transformer/
            │           └── diffusion_pytorch_model.safetensors
            └── chinese-wav2vec2-base/       (audio encoder)

        Subpaths within the backbone are driven by config/echomimic_config.yaml
        (transformer_subpath, vae_subpath, text_encoder_subpath, etc.)
        """

        def _load():
            import inspect
            from omegaconf import OmegaConf
            from transformers import AutoTokenizer, Wav2Vec2FeatureExtractor
            from safetensors.torch import load_file

            from .echomimic_lib.wan_transformer3d_audio_2512 import WanTransformerAudioMask3DModel
            from .echomimic_lib.wan_vae import AutoencoderKLWan
            from .echomimic_lib.wan_text_encoder import WanT5EncoderModel
            from .echomimic_lib.wan_image_encoder import CLIPModel
            from .echomimic_lib.fm_solvers_unipc import FlowUniPCMultistepScheduler
            from .echomimic_lib.pipeline_wan_fun_inpaint_audio_2512 import WanFunInpaintAudioPipeline
            from .echomimic_lib.wav2vec2 import Wav2Vec2Model

            backbone_path = os.path.join(self.model_path, "Wan2.1-Fun-V1.1-1.3B-InP")
            flash_pro_path = os.path.join(self.model_path, "EchoMimicV3", "echomimicv3-flash-pro")
            wav2vec_path = os.path.join(self.model_path, "chinese-wav2vec2-base")
            config_path = os.path.join(
                os.path.dirname(os.path.dirname(os.path.dirname(os.path.dirname(__file__)))),
                "config", "echomimic_config.yaml",
            )

            config = OmegaConf.load(config_path)
            dtype = self.weight_dtype

            # Helper to filter kwargs for a class constructor
            def filter_kwargs(cls, kwargs):
                sig = inspect.signature(cls.__init__)
                return {k: v for k, v in kwargs.items() if k in sig.parameters}

            # 1. Transformer (load backbone then overlay Flash Pro weights)
            #    HF repo has flat layout — config's transformer_subpath ("./" = root)
            logger.info("Loading EchoMimicV3 transformer from backbone...")
            transformer_kwargs = OmegaConf.to_container(
                config.get("transformer_additional_kwargs", {}), resolve=True,
            )
            transformer_subpath = transformer_kwargs.pop("transformer_subpath", "transformer")
            transformer_dir = os.path.normpath(os.path.join(backbone_path, transformer_subpath))
            transformer = WanTransformerAudioMask3DModel.from_pretrained(
                transformer_dir,
                transformer_additional_kwargs=transformer_kwargs,
                low_cpu_mem_usage=True,
                torch_dtype=dtype,
            )
            # Overlay Flash Pro fine-tuned weights (HF repo is flat — no transformer/ subdir)
            fp_weights = os.path.join(flash_pro_path, "diffusion_pytorch_model.safetensors")
            if os.path.exists(fp_weights):
                logger.info(f"Loading Flash Pro weights: {fp_weights}")
                state_dict = load_file(fp_weights)
                # assign=True is required because the backbone was loaded with
                # low_cpu_mem_usage=True, which creates meta tensors.  Without
                # assign, load_state_dict copies into the meta placeholders —
                # a silent no-op that leaves all 220 audio_injection / cross_attn
                # audio keys as uninitialised meta tensors.
                m, u = transformer.load_state_dict(state_dict, strict=False, assign=True)
                logger.info(f"Flash Pro weights loaded (missing={len(m)}, unexpected={len(u)})")
            else:
                logger.warning(f"Flash Pro weights not found at {fp_weights}, using backbone only")

            # 2. VAE (from_pretrained expects a FILE path, not directory)
            logger.info("Loading VAE...")
            vae_kwargs = OmegaConf.to_container(config.get("vae_kwargs", {}), resolve=True)
            vae_subpath = vae_kwargs.pop("vae_subpath", "Wan2.1_VAE.pth")
            vae = AutoencoderKLWan.from_pretrained(
                os.path.join(backbone_path, vae_subpath),
                additional_kwargs=vae_kwargs,
            ).to(dtype)

            # 3. Tokenizer
            logger.info("Loading tokenizer...")
            te_kwargs = OmegaConf.to_container(
                config.get("text_encoder_kwargs", {}), resolve=True,
            )
            tokenizer_subpath = te_kwargs.pop("tokenizer_subpath", "google/umt5-xxl")
            tokenizer_path = os.path.join(backbone_path, tokenizer_subpath)
            if not os.path.exists(tokenizer_path):
                tokenizer_path = tokenizer_subpath  # Fall back to HF hub ID
            tokenizer = AutoTokenizer.from_pretrained(tokenizer_path)

            # 4. Text encoder (from_pretrained expects a FILE path)
            logger.info("Loading text encoder...")
            te_subpath = te_kwargs.pop("text_encoder_subpath", "text_encoder")
            text_encoder = WanT5EncoderModel.from_pretrained(
                os.path.join(backbone_path, te_subpath),
                additional_kwargs=te_kwargs,
                low_cpu_mem_usage=True,
                torch_dtype=dtype,
            ).eval()

            # 5. Scheduler (FlowUniPC for Flash Pro — fast 8-step)
            logger.info("Loading scheduler...")
            sched_kwargs = OmegaConf.to_container(
                config.get("scheduler_kwargs", {}), resolve=True,
            )
            sched_kwargs["shift"] = 1  # Required for FlowUniPC
            scheduler = FlowUniPCMultistepScheduler(
                **filter_kwargs(FlowUniPCMultistepScheduler, sched_kwargs),
            )

            # 6. CLIP image encoder (from_pretrained expects a FILE path)
            logger.info("Loading CLIP image encoder...")
            ie_kwargs = OmegaConf.to_container(
                config.get("image_encoder_kwargs", {}), resolve=True,
            )
            ie_subpath = ie_kwargs.pop("image_encoder_subpath", "image_encoder")
            clip_image_encoder = CLIPModel.from_pretrained(
                os.path.join(backbone_path, ie_subpath),
            ).to(dtype).eval()

            # 7. Build pipeline
            logger.info("Building EchoMimicV3 pipeline...")
            pipeline = WanFunInpaintAudioPipeline(
                transformer=transformer,
                vae=vae,
                tokenizer=tokenizer,
                text_encoder=text_encoder,
                scheduler=scheduler,
                clip_image_encoder=clip_image_encoder,
            )
            pipeline.to(device=self.device)

            # 8. Wav2Vec2 audio encoder (runs on CPU to save VRAM)
            logger.info("Loading Wav2Vec2 audio encoder...")
            audio_encoder = Wav2Vec2Model.from_pretrained(
                wav2vec_path, local_files_only=True,
                attn_implementation="eager",
            ).to("cpu")
            audio_encoder.feature_extractor._freeze_parameters()
            wav2vec_extractor = Wav2Vec2FeatureExtractor.from_pretrained(
                wav2vec_path, local_files_only=True,
            )

            return pipeline, audio_encoder, wav2vec_extractor

        try:
            logger.info("Loading EchoMimicV3 Flash Pro models...")
            self.pipeline, self.audio_encoder, self.wav2vec_extractor = await asyncio.to_thread(_load)
            self.is_loaded = True
            self.neural_available = True
            logger.info("EchoMimicV3 Flash Pro loaded successfully")
        except Exception as e:
            logger.error(f"Failed to load EchoMimicV3: {e}\n{traceback.format_exc()}")
            self.is_loaded = False
            self.neural_available = False
            raise

    async def generate_frames(
        self,
        source_image: np.ndarray,
        audio_path: str,
        audio_data: np.ndarray,
        sample_rate: int = 16000,
        fps: int = 25,
        max_frames_per_chunk: int = 81,
        prompt: str = "A person is speaking.",
        negative_prompt: str = "Bad quality, blurry, distorted hands, extra fingers.",
        seed: int = 43,
        guidance_scale: float = 6.0,
        audio_guidance_scale: float = 3.0,
        num_inference_steps: int = 8,
    ) -> List[np.ndarray]:
        """Generate full-body animated frames from image + audio.

        Handles long audio by chunking into segments of max_frames_per_chunk
        frames with overlap blending for smooth transitions.

        Args:
            source_image: Avatar image (BGR uint8, any resolution)
            audio_path: Path to audio file (used for duration reference)
            audio_data: Audio waveform (mono float32)
            sample_rate: Audio sample rate (default 16kHz)
            fps: Output FPS (default 25)
            max_frames_per_chunk: Max frames per diffusion pass (81 for Flash Pro)
            prompt: Text prompt describing the scene
            negative_prompt: Negative prompt for classifier-free guidance
            seed: Random seed for reproducibility
            guidance_scale: CFG scale
            audio_guidance_scale: Audio guidance scale
            num_inference_steps: Diffusion steps (8 for Flash Pro)

        Returns:
            List of BGR uint8 frames
        """
        if not self.neural_available:
            raise RuntimeError("EchoMimicV3 models not loaded")

        total_frames = int(len(audio_data) / sample_rate * fps)
        if total_frames < 1:
            return []

        logger.info(f"EchoMimicV3: generating {total_frames} frames ({total_frames/fps:.1f}s)")

        # Preprocess image
        pil_image, sample_h, sample_w = self._preprocess_image(source_image)

        # Load audio at 16kHz (no normalization — use ElevenLabs audio as-is)
        import librosa
        mel_input, sr = librosa.load(audio_path, sr=16000)

        if total_frames <= max_frames_per_chunk:
            # Single chunk — straightforward
            frames = await self._generate_chunk(
                pil_image, mel_input, sr, total_frames,
                sample_h, sample_w, prompt, negative_prompt,
                seed, guidance_scale, audio_guidance_scale,
                num_inference_steps,
            )
        else:
            # Multi-chunk with overlap blending
            frames = await self._generate_chunked(
                pil_image, mel_input, sr, total_frames, fps,
                max_frames_per_chunk, sample_h, sample_w,
                prompt, negative_prompt, seed,
                guidance_scale, audio_guidance_scale,
                num_inference_steps,
            )

        logger.info(f"EchoMimicV3: generated {len(frames)} frames")
        return frames

    async def _generate_chunk(
        self,
        pil_image: Image.Image,
        audio_waveform: np.ndarray,
        sr: int,
        num_frames: int,
        sample_h: int,
        sample_w: int,
        prompt: str,
        negative_prompt: str,
        seed: int,
        guidance_scale: float,
        audio_guidance_scale: float,
        num_inference_steps: int,
    ) -> List[np.ndarray]:
        """Generate a single chunk of frames."""

        def _run():
            from einops import rearrange
            from .echomimic_lib.utils import get_image_to_video_latent2

            # EchoMimicV3 VAE temporal compression requires num_frames % 4 == 1.
            # Pad to the next valid value and trim output afterward.
            actual_frames = num_frames
            gen_frames = num_frames
            remainder = (gen_frames - 1) % 4
            if remainder != 0:
                gen_frames = num_frames + (4 - remainder)
                logger.info(f"Padding chunk {num_frames} → {gen_frames} frames (VAE temporal alignment)")

            # Trim/pad audio to match padded frame count
            audio_samples_needed = int(gen_frames / 25 * sr)
            audio_clip = audio_waveform[:audio_samples_needed]
            if len(audio_clip) < audio_samples_needed:
                audio_clip = np.pad(audio_clip, (0, audio_samples_needed - len(audio_clip)))

            # Extract audio embeddings
            audio_embeds = self._extract_audio_embeddings(audio_clip, sr, gen_frames)

            # Prepare image latents
            input_video, input_video_mask, clip_image = get_image_to_video_latent2(
                pil_image, None, gen_frames, [sample_h, sample_w],
            )

            generator = torch.Generator(device=self.device).manual_seed(seed)

            with torch.no_grad():
                sample = self.pipeline(
                    prompt=prompt,
                    num_frames=gen_frames,
                    negative_prompt=negative_prompt,
                    audio_embeds=audio_embeds,
                    audio_scale=1.0,
                    ip_mask=None,  # Flash Pro: no face mask needed
                    height=sample_h,
                    width=sample_w,
                    generator=generator,
                    guidance_scale=guidance_scale,
                    audio_guidance_scale=audio_guidance_scale,
                    num_inference_steps=num_inference_steps,
                    video=input_video,
                    mask_video=input_video_mask,
                    clip_image=clip_image,
                    shift=5,
                ).videos  # [B, C, T, H, W]

            # Convert tensor to BGR frames, trimming padding back to actual count
            frames = self._tensor_to_bgr_frames(sample, actual_frames)
            return frames

        return await asyncio.to_thread(_run)

    async def _generate_chunked(
        self,
        pil_image: Image.Image,
        audio_waveform: np.ndarray,
        sr: int,
        total_frames: int,
        fps: int,
        max_frames: int,
        sample_h: int,
        sample_w: int,
        prompt: str,
        negative_prompt: str,
        seed: int,
        guidance_scale: float,
        audio_guidance_scale: float,
        num_inference_steps: int,
    ) -> List[np.ndarray]:
        """Generate long video by chunking with overlap blending."""
        overlap = 8  # Frames to blend between chunks
        stride = max_frames - overlap  # Non-overlapping portion
        result_frames: List[np.ndarray] = []

        chunk_index = 0
        for chunk_start in range(0, total_frames, stride):
            chunk_end = min(chunk_start + max_frames, total_frames)
            chunk_num_frames = chunk_end - chunk_start

            # Minimum viable chunk
            if chunk_num_frames < 5:
                break

            logger.info(
                f"EchoMimicV3 chunk {chunk_index}: frames {chunk_start}-{chunk_end} "
                f"({chunk_num_frames} frames)"
            )

            # Extract audio segment for this chunk
            audio_start = int(chunk_start / fps * sr)
            audio_end = int(chunk_end / fps * sr)
            chunk_audio = audio_waveform[audio_start:audio_end]

            chunk_frames = await self._generate_chunk(
                pil_image, chunk_audio, sr, chunk_num_frames,
                sample_h, sample_w, prompt, negative_prompt,
                seed + chunk_index,  # Different seed per chunk for variety
                guidance_scale, audio_guidance_scale,
                num_inference_steps,
            )

            if chunk_start == 0:
                # First chunk — take all frames
                result_frames.extend(chunk_frames)
            else:
                # Blend overlap region with linear crossfade
                for j in range(min(overlap, len(chunk_frames))):
                    if len(result_frames) > overlap - j:
                        alpha = j / overlap
                        idx = len(result_frames) - overlap + j
                        result_frames[idx] = cv2.addWeighted(
                            result_frames[idx], 1.0 - alpha,
                            chunk_frames[j], alpha, 0,
                        )
                # Append non-overlapping portion
                if overlap < len(chunk_frames):
                    result_frames.extend(chunk_frames[overlap:])

            chunk_index += 1

            # Yield to event loop between chunks
            await asyncio.sleep(0)

        return result_frames[:total_frames]

    def _preprocess_image(self, source_image: np.ndarray):
        """Convert BGR numpy → PIL RGB and compute optimal sample size.

        Auto-scales to fit within 768x768 area, snaps to multiples of 16.
        """
        # BGR → RGB
        rgb = cv2.cvtColor(source_image, cv2.COLOR_BGR2RGB)
        pil_image = Image.fromarray(rgb)

        w, h = pil_image.size
        max_area = 768 * 768
        aspect = w / h

        if w * h > max_area:
            # Scale down to fit
            new_h = int((max_area / aspect) ** 0.5)
            new_w = int(new_h * aspect)
        else:
            new_h, new_w = h, w

        # Snap to multiples of 16
        new_h = (new_h // 16) * 16
        new_w = (new_w // 16) * 16

        # Minimum size
        new_h = max(new_h, 256)
        new_w = max(new_w, 256)

        logger.info(f"EchoMimicV3 image size: {w}x{h} → {new_w}x{new_h}")
        return pil_image, new_h, new_w

    def _extract_audio_embeddings(
        self, audio_waveform: np.ndarray, sr: int, num_frames: int,
    ) -> torch.Tensor:
        """Extract wav2vec features and create windowed embeddings.

        Returns: [1, num_frames, window_size, num_layers, hidden_dim] tensor
        """
        from einops import rearrange

        # Wav2vec feature extraction
        audio_feature = np.squeeze(
            self.wav2vec_extractor(audio_waveform, sampling_rate=sr).input_values
        )
        audio_feature = torch.from_numpy(audio_feature).float().to("cpu").unsqueeze(0)

        with torch.no_grad():
            embeddings = self.audio_encoder(
                audio_feature, seq_len=int(num_frames), output_hidden_states=True,
            )

        # Stack hidden states from all layers (skip layer 0)
        audio_emb = torch.stack(embeddings.hidden_states[1:], dim=1).squeeze(0)
        audio_emb = rearrange(audio_emb, "b s d -> s b d")  # [seq_len, layers, hidden]

        audio_emb = audio_emb.to(device=self.device, dtype=self.weight_dtype)

        # Create windowed context embeddings (context: 2 frames before/after, stride 1)
        window_half = 2
        indices = (torch.arange(2 * window_half + 1) - window_half) * 1
        center_indices = torch.arange(0, num_frames, 1).unsqueeze(1) + indices.unsqueeze(0)
        center_indices = torch.clamp(center_indices, min=0, max=audio_emb.shape[0] - 1)

        audio_embeds = audio_emb[center_indices]  # [F, window, layers, hidden]
        audio_embeds = audio_embeds.unsqueeze(0).to(device=self.device)  # [1, F, window, layers, hidden]

        return audio_embeds

    @staticmethod
    def _loudness_normalize(
        audio: np.ndarray, sr: int, target_lufs: float = -23.0,
    ) -> np.ndarray:
        """Normalize audio loudness to target LUFS."""
        try:
            import pyloudnorm as pyln

            meter = pyln.Meter(sr)
            loudness = meter.integrated_loudness(audio)
            if abs(loudness) > 100:
                # Audio is silent or nearly silent
                return audio
            return pyln.normalize.loudness(audio, loudness, target_lufs)
        except Exception:
            # Fallback: simple peak normalization
            peak = np.max(np.abs(audio))
            if peak > 0:
                return audio / peak * 0.9
            return audio

    @staticmethod
    def _tensor_to_bgr_frames(
        video_tensor: torch.Tensor, num_frames: int,
    ) -> List[np.ndarray]:
        """Convert pipeline output tensor [B, C, T, H, W] to list of BGR uint8 frames."""
        from einops import rearrange

        # [B, C, T, H, W] → [T, C, H, W] (take first batch)
        video = video_tensor[0]  # [C, T, H, W]
        video = video[:, :num_frames]  # Trim to requested frames

        frames = []
        for t in range(video.shape[1]):
            # [C, H, W] → [H, W, C], scale to 0-255
            frame_rgb = video[:, t].permute(1, 2, 0).cpu().float().numpy()
            frame_rgb = np.clip(frame_rgb * 255.0, 0, 255).astype(np.uint8)
            # RGB → BGR for OpenCV compatibility
            frame_bgr = cv2.cvtColor(frame_rgb, cv2.COLOR_RGB2BGR)
            frames.append(frame_bgr)

        return frames

    def unload(self):
        """Free GPU memory."""
        if self.pipeline is not None:
            del self.pipeline
            self.pipeline = None
        if self.audio_encoder is not None:
            del self.audio_encoder
            self.audio_encoder = None
        self.wav2vec_extractor = None
        self.is_loaded = False
        self.neural_available = False
        gc.collect()
        if torch.cuda.is_available():
            torch.cuda.empty_cache()
        logger.info("EchoMimicV3 models unloaded")
