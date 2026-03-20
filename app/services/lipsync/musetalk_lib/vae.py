"""
VAE (Variational Autoencoder) wrapper for MuseTalk.
Vendored from MuseTalk models/vae.py with configurable model path.
Uses stabilityai/sd-vae-ft-mse for encoding/decoding face images.
"""
import cv2
import numpy as np
import torch
import torchvision.transforms as transforms
from diffusers import AutoencoderKL


class VAE:
    def __init__(self, model_path, resized_img=256, use_float16=False, device=None):
        self.model_path = model_path
        self.device = device or torch.device(
            "cuda" if torch.cuda.is_available() else "cpu"
        )
        self.vae = AutoencoderKL.from_pretrained(str(model_path))
        self.vae.to(self.device)

        if use_float16:
            self.vae = self.vae.half()
            self._use_float16 = True
        else:
            self._use_float16 = False

        self.scaling_factor = self.vae.config.scaling_factor
        self.transform = transforms.Normalize(
            mean=[0.5, 0.5, 0.5], std=[0.5, 0.5, 0.5],
        )
        self._resized_img = resized_img
        self._mask_tensor = self._get_mask_tensor()

    def _get_mask_tensor(self):
        """Mask: top half = 1 (keep), bottom half = 0 (to be generated)."""
        mask = torch.zeros((self._resized_img, self._resized_img))
        mask[: self._resized_img // 2, :] = 1
        return mask

    def preprocess_img(self, img, half_mask=False):
        """Preprocess BGR numpy image (or file path) → [1, 3, H, W] tensor."""
        if isinstance(img, str):
            raw = cv2.imread(img)
            raw = cv2.cvtColor(raw, cv2.COLOR_BGR2RGB)
            raw = cv2.resize(
                raw,
                (self._resized_img, self._resized_img),
                interpolation=cv2.INTER_LANCZOS4,
            )
        else:
            raw = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)
            if raw.shape[0] != self._resized_img or raw.shape[1] != self._resized_img:
                raw = cv2.resize(
                    raw,
                    (self._resized_img, self._resized_img),
                    interpolation=cv2.INTER_LANCZOS4,
                )

        x = raw.astype(np.float32) / 255.0  # [H, W, 3]
        x = torch.from_numpy(x).permute(2, 0, 1).float()  # [3, H, W]

        if half_mask:
            x = x * (self._mask_tensor > 0.5)

        x = self.transform(x)  # Normalize to [-1, 1]
        x = x.unsqueeze(0).to(self.device)  # [1, 3, H, W]
        return x

    def encode_latents(self, image):
        """Encode image tensor → latent variables."""
        with torch.no_grad():
            init_latent_dist = self.vae.encode(image.to(self.vae.dtype)).latent_dist
        return self.scaling_factor * init_latent_dist.sample()

    def decode_latents(self, latents):
        """Decode latent variables → BGR numpy image(s)."""
        latents = (1 / self.scaling_factor) * latents
        image = self.vae.decode(latents.to(self.vae.dtype)).sample
        image = (image / 2 + 0.5).clamp(0, 1)
        image = image.detach().cpu().permute(0, 2, 3, 1).float().numpy()
        image = (image * 255).round().astype("uint8")
        image = image[..., ::-1]  # RGB → BGR
        return image

    def get_latents_for_unet(self, img):
        """Prepare 8-channel latent input for UNet.

        Returns [1, 8, 32, 32]: concat of masked_latents + ref_latents.
        - masked_latents: top half preserved, bottom half zeroed (to be generated)
        - ref_latents: full reference face encoding
        """
        ref_image_masked = self.preprocess_img(img, half_mask=True)
        masked_latents = self.encode_latents(ref_image_masked)

        ref_image_full = self.preprocess_img(img, half_mask=False)
        ref_latents = self.encode_latents(ref_image_full)

        return torch.cat([masked_latents, ref_latents], dim=1)
