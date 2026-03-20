"""
Audio processor for MuseTalk using Whisper-tiny.
Vendored from MuseTalk utils/audio_processor.py with numpy array support.
Extracts per-frame audio embeddings for UNet cross-attention.
"""
import math

import librosa
import numpy as np
import torch
from einops import rearrange
from transformers import AutoFeatureExtractor


class AudioProcessor:
    """Extracts Whisper mel features from audio for MuseTalk.

    Flow:
    1. get_audio_feature(): audio → mel spectrogram features (30s segments)
    2. get_whisper_chunk(): mel features → per-frame audio embeddings [T, 50, 384]
       (run through Whisper encoder, stack hidden states, window per video frame)
    """

    def __init__(self, feature_extractor_path):
        self.feature_extractor = AutoFeatureExtractor.from_pretrained(
            str(feature_extractor_path)
        )

    def get_audio_feature(self, wav_path, weight_dtype=None):
        """Load audio from file and extract mel features."""
        librosa_output, sampling_rate = librosa.load(wav_path, sr=16000)
        assert sampling_rate == 16000
        return self._extract_features(librosa_output, sampling_rate, weight_dtype)

    def get_audio_feature_from_array(self, audio_data, sample_rate=16000, weight_dtype=None):
        """Extract mel features from numpy audio array.

        Args:
            audio_data: Mono float32 audio waveform.
            sample_rate: Input sample rate (will resample to 16kHz if needed).
            weight_dtype: Optional torch dtype for features.

        Returns:
            Tuple of (list of mel feature tensors, audio_length in samples at 16kHz).
        """
        if sample_rate != 16000:
            audio_data = librosa.resample(
                audio_data, orig_sr=sample_rate, target_sr=16000,
            )
        return self._extract_features(audio_data, 16000, weight_dtype)

    def _extract_features(self, audio_data, sample_rate, weight_dtype):
        """Split audio into 30s segments and extract mel features."""
        segment_length = 30 * sample_rate
        segments = [
            audio_data[i : i + segment_length]
            for i in range(0, len(audio_data), segment_length)
        ]

        features = []
        for segment in segments:
            audio_feature = self.feature_extractor(
                segment, return_tensors="pt", sampling_rate=sample_rate,
            ).input_features
            if weight_dtype is not None:
                audio_feature = audio_feature.to(dtype=weight_dtype)
            features.append(audio_feature)

        return features, len(audio_data)

    def get_whisper_chunk(
        self,
        whisper_input_features,
        device,
        weight_dtype,
        whisper,
        librosa_length,
        fps=25,
        audio_padding_length_left=2,
        audio_padding_length_right=2,
    ):
        """Run Whisper encoder and extract per-frame audio embeddings.

        Args:
            whisper_input_features: List of mel feature tensors from get_audio_feature.
            device: Torch device.
            weight_dtype: Torch dtype (float16/float32).
            whisper: WhisperModel instance.
            librosa_length: Total audio length in samples at 16kHz.
            fps: Video frame rate.
            audio_padding_length_left: Left context frames.
            audio_padding_length_right: Right context frames.

        Returns:
            Tensor of shape [num_frames, 50, 384] — per-frame audio embeddings
            for UNet cross-attention (10 time steps * 5 hidden layers * 384 dim).
        """
        # Window size: 2 whisper steps per frame * (left + right + 1) context
        audio_feature_length_per_frame = 2 * (
            audio_padding_length_left + audio_padding_length_right + 1
        )  # = 10

        # Run Whisper encoder on each 30s segment
        whisper_feature = []
        for input_feature in whisper_input_features:
            input_feature = input_feature.to(device).to(weight_dtype)
            audio_feats = whisper.encoder(
                input_feature, output_hidden_states=True,
            ).hidden_states
            # Stack all hidden states: [batch, time, num_layers, hidden_dim]
            audio_feats = torch.stack(audio_feats, dim=2)
            whisper_feature.append(audio_feats)

        # Concatenate segments along time axis
        whisper_feature = torch.cat(whisper_feature, dim=1)

        # Trim to actual audio length (remove padding from last segment)
        sr = 16000
        audio_fps = 50  # Whisper time resolution: 50 steps/second
        fps = int(fps)
        whisper_idx_multiplier = audio_fps / fps
        num_frames = math.floor((librosa_length / sr) * fps)
        actual_length = math.floor((librosa_length / sr) * audio_fps)
        whisper_feature = whisper_feature[:, :actual_length, ...]

        # Add zero-padding for context window
        padding_nums = math.ceil(whisper_idx_multiplier)
        whisper_feature = torch.cat(
            [
                torch.zeros_like(
                    whisper_feature[:, : padding_nums * audio_padding_length_left]
                ),
                whisper_feature,
                torch.zeros_like(
                    whisper_feature[:, : padding_nums * 3 * audio_padding_length_right]
                ),
            ],
            dim=1,
        )

        # Extract per-frame audio windows
        audio_prompts = []
        for frame_index in range(num_frames):
            audio_index = math.floor(frame_index * whisper_idx_multiplier)
            audio_clip = whisper_feature[
                :, audio_index : audio_index + audio_feature_length_per_frame
            ]
            if audio_clip.shape[1] < audio_feature_length_per_frame:
                # Pad if we're at the edge
                pad_size = audio_feature_length_per_frame - audio_clip.shape[1]
                audio_clip = torch.cat(
                    [audio_clip, torch.zeros_like(audio_clip[:, :pad_size])],
                    dim=1,
                )
            audio_prompts.append(audio_clip)

        # [T, 10, 5, 384] → [T, 50, 384]
        audio_prompts = torch.cat(audio_prompts, dim=0)
        audio_prompts = rearrange(audio_prompts, "b c h w -> b (c h) w")
        return audio_prompts
