"""
Whisper Transcription Service - Transcribes audio to text using faster-whisper.
"""
import os
import tempfile
from typing import Optional
from loguru import logger

from config.settings import settings


class WhisperTranscriptionService:
    """Transcribes audio using faster-whisper (CTranslate2-based Whisper)."""

    def __init__(self):
        self.model = None
        self.model_size = settings.whisper_model_size
        self.is_loaded = False
        logger.info(f"Whisper service initialized (model: {self.model_size})")

    async def load_model(self):
        """Load Whisper model."""
        if self.is_loaded:
            return

        try:
            from faster_whisper import WhisperModel

            # Use CPU for Whisper — the base model is tiny (74M params) and
            # runs in ~1-2s on CPU.  CTranslate2's CUDA kernels can hit PTX
            # incompatibilities on newer GPUs (H200), and keeping the GPU
            # free for LivePortrait/MuseTalk is more important.
            logger.info(f"Loading faster-whisper model ({self.model_size}) on cpu...")
            self.model = WhisperModel(
                self.model_size,
                device="cpu",
                compute_type="int8",
            )
            self.is_loaded = True
            logger.info(f"Whisper model loaded successfully on cpu")
        except ImportError:
            logger.warning("faster-whisper not installed, transcription will fail")
        except Exception as e:
            logger.error(f"Failed to load Whisper: {e}")

    async def transcribe(
        self,
        audio_path: str,
        language: str = "en",
    ) -> dict:
        """
        Transcribe audio file to text.

        Args:
            audio_path: Path to audio file
            language: Language code

        Returns:
            dict with text, language, duration, segments
        """
        if self.model is None:
            await self.load_model()

        if self.model is None:
            raise RuntimeError("Whisper model not loaded")

        try:
            whisper_language = None if language in (None, "", "auto") else language

            segments_iter, info = self.model.transcribe(
                audio_path,
                language=whisper_language,
                task="transcribe",
            )

            segments = []
            full_text_parts = []
            for seg in segments_iter:
                segments.append({
                    "start": seg.start,
                    "end": seg.end,
                    "text": seg.text.strip(),
                })
                full_text_parts.append(seg.text.strip())

            return {
                "text": " ".join(full_text_parts),
                "language": info.language,
                "segments": segments,
                "duration": segments[-1]["end"] if segments else 0.0,
            }

        except Exception as e:
            logger.error(f"Transcription failed: {e}")
            raise

    async def transcribe_bytes(
        self,
        audio_bytes: bytes,
        language: str = "en",
        filename: str = "audio.wav",
    ) -> dict:
        """Transcribe audio from bytes."""
        suffix = os.path.splitext(filename)[1] or ".wav"
        with tempfile.NamedTemporaryFile(suffix=suffix, delete=False) as f:
            f.write(audio_bytes)
            temp_path = f.name

        try:
            result = await self.transcribe(temp_path, language)
            return result
        finally:
            if os.path.exists(temp_path):
                os.remove(temp_path)
