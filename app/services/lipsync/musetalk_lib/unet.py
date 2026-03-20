"""
UNet wrapper for MuseTalk lip-sync inference.
Vendored from MuseTalk models/unet.py.
Uses diffusers UNet2DConditionModel with MuseTalk-specific config + weights.
"""
import json
import math

import torch
import torch.nn as nn
from diffusers import UNet2DConditionModel


class PositionalEncoding(nn.Module):
    """Sinusoidal positional encoding for audio embeddings."""

    def __init__(self, d_model=384, max_len=5000):
        super(PositionalEncoding, self).__init__()
        pe = torch.zeros(max_len, d_model)
        position = torch.arange(0, max_len, dtype=torch.float).unsqueeze(1)
        div_term = torch.exp(
            torch.arange(0, d_model, 2).float() * (-math.log(10000.0) / d_model)
        )
        pe[:, 0::2] = torch.sin(position * div_term)
        pe[:, 1::2] = torch.cos(position * div_term)
        pe = pe.unsqueeze(0)
        self.register_buffer("pe", pe)

    def forward(self, x):
        b, seq_len, d_model = x.size()
        pe = self.pe[:, :seq_len, :]
        x = x + pe.to(x.device)
        return x


class UNet:
    """MuseTalk UNet wrapper around diffusers UNet2DConditionModel.

    Architecture: SD v1.4 UNet modified for lip-sync:
    - in_channels=8 (4ch masked + 4ch reference latents)
    - cross_attention_dim=384 (Whisper-tiny hidden dim)
    - Single-step inference (timestep=0)
    """

    def __init__(self, unet_config, model_path, use_float16=False, device=None):
        with open(str(unet_config), "r") as f:
            config = json.load(f)

        self.model = UNet2DConditionModel(**config)
        self.pe = PositionalEncoding(d_model=384)

        self.device = device or torch.device(
            "cuda" if torch.cuda.is_available() else "cpu"
        )

        weights = torch.load(
            str(model_path),
            map_location=self.device,
            weights_only=False,
        )
        self.model.load_state_dict(weights)

        if use_float16:
            self.model = self.model.half()
            self.pe = self.pe.half()

        self.model.to(self.device)
        self.pe.to(self.device)
