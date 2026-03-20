"""
GPU-Accelerated OCR Service using EasyOCR

Performance comparison vs Tesseract:
- Tesseract (CPU): ~3-8 seconds per page
- EasyOCR (GPU): ~0.2-0.5 seconds per page
- Speed improvement: 10-20x faster
"""
import os
import uuid
import asyncio
from datetime import datetime
from typing import List, Dict, Any, Optional, Tuple
from pathlib import Path
from concurrent.futures import ThreadPoolExecutor

import torch
import numpy as np
from PIL import Image
import cv2
from loguru import logger

# EasyOCR for GPU-accelerated text recognition
import easyocr

# PDF handling
try:
    import pdf2image
    PDF_SUPPORT = True
except ImportError:
    PDF_SUPPORT = False
    logger.warning("pdf2image not installed. PDF OCR will not be available.")


class GPUOCRService:
    """
    GPU-accelerated OCR service using EasyOCR.

    Features:
    - CUDA GPU acceleration (10-20x faster than Tesseract)
    - 80+ language support
    - Bounding box extraction with confidence scores
    - Batch processing for multiple images
    - PDF support with parallel page processing
    """

    def __init__(self):
        self.reader: Optional[easyocr.Reader] = None
        self.current_languages: List[str] = []
        self.executor = ThreadPoolExecutor(max_workers=4)
        self.device = "cuda" if torch.cuda.is_available() else "cpu"
        self._lock = asyncio.Lock()

        logger.info(f"GPUOCRService initialized with device: {self.device}")

    async def load_model(self, languages: List[str] = ["en"]) -> None:
        """Load EasyOCR model with specified languages."""
        async with self._lock:
            if self.reader is not None and set(languages) == set(self.current_languages):
                return

            logger.info(f"Loading EasyOCR model for languages: {languages}")

            # Run in thread pool to avoid blocking
            loop = asyncio.get_event_loop()
            self.reader = await loop.run_in_executor(
                self.executor,
                lambda: easyocr.Reader(
                    languages,
                    gpu=torch.cuda.is_available(),
                    model_storage_directory="./models/easyocr",
                    download_enabled=True
                )
            )
            self.current_languages = languages
            logger.info("EasyOCR model loaded successfully")

    def _ensure_model_loaded(self) -> None:
        """Synchronous model loading for thread pool execution."""
        if self.reader is None:
            self.reader = easyocr.Reader(
                ["en"],
                gpu=torch.cuda.is_available(),
                model_storage_directory="./models/easyocr",
                download_enabled=True
            )
            self.current_languages = ["en"]

    async def extract_text(
        self,
        image_path: str,
        language: str = "en",
        options: Optional[Dict[str, Any]] = None
    ) -> Dict[str, Any]:
        """
        Extract text from a single image.

        Args:
            image_path: Path to the image file
            language: Language code (e.g., "en", "es", "zh")
            options: OCR options (preserve_formatting, detect_orientation, etc.)

        Returns:
            ExtractedText-compatible dictionary with content, confidence, bounding boxes
        """
        options = options or {}

        # Map language codes
        lang_map = {
            "eng": "en",
            "spa": "es",
            "fra": "fr",
            "deu": "de",
            "chi_sim": "ch_sim",
            "chi_tra": "ch_tra",
            "jpn": "ja",
            "kor": "ko",
            "ara": "ar",
            "hin": "hi",
        }
        lang = lang_map.get(language, language)

        # Load model if needed
        if self.reader is None or lang not in self.current_languages:
            await self.load_model([lang])

        # Run OCR in thread pool
        loop = asyncio.get_event_loop()
        result = await loop.run_in_executor(
            self.executor,
            self._extract_text_sync,
            image_path,
            options
        )

        return result

    def _extract_text_sync(
        self,
        image_path: str,
        options: Dict[str, Any]
    ) -> Dict[str, Any]:
        """Synchronous text extraction (runs in thread pool)."""
        self._ensure_model_loaded()

        start_time = datetime.now()

        # Read image
        image = cv2.imread(image_path)
        if image is None:
            raise ValueError(f"Could not read image: {image_path}")

        # Get image dimensions for bounding box normalization
        height, width = image.shape[:2]

        # Run EasyOCR
        # detail=1 gives us bounding boxes
        # paragraph=False keeps individual words
        results = self.reader.readtext(
            image,
            detail=1,
            paragraph=False,
            contrast_ths=0.1,
            adjust_contrast=0.5,
        )

        # Process results
        bounding_boxes = []
        texts = []
        total_confidence = 0.0

        for bbox, text, confidence in results:
            if not text.strip():
                continue

            texts.append(text)
            total_confidence += confidence

            # bbox is [[x1,y1], [x2,y1], [x2,y2], [x1,y2]]
            x_coords = [p[0] for p in bbox]
            y_coords = [p[1] for p in bbox]

            x = min(x_coords)
            y = min(y_coords)
            w = max(x_coords) - x
            h = max(y_coords) - y

            bounding_boxes.append({
                "x": int(x),
                "y": int(y),
                "width": int(w),
                "height": int(h),
                "text": text,
                "confidence": float(confidence)
            })

        # Calculate overall confidence
        avg_confidence = total_confidence / len(results) if results else 0.0

        # Get file metadata
        file_stat = os.stat(image_path)
        filename = os.path.basename(image_path)
        ext = os.path.splitext(filename)[1].lower()

        mime_types = {
            ".png": "image/png",
            ".jpg": "image/jpeg",
            ".jpeg": "image/jpeg",
            ".bmp": "image/bmp",
            ".gif": "image/gif",
            ".tiff": "image/tiff",
            ".tif": "image/tiff",
            ".webp": "image/webp",
        }

        processing_time = (datetime.now() - start_time).total_seconds()

        return {
            "id": str(uuid.uuid4()),
            "content": " ".join(texts),
            "confidence": avg_confidence,
            "boundingBoxes": bounding_boxes,
            "language": self.current_languages[0] if self.current_languages else "en",
            "processedAt": datetime.now().isoformat(),
            "processingTimeSeconds": processing_time,
            "metadata": {
                "filename": filename,
                "size": file_stat.st_size,
                "mimeType": mime_types.get(ext, "application/octet-stream"),
                "originalPath": image_path,
                "imageWidth": width,
                "imageHeight": height,
                "device": self.device
            }
        }

    async def extract_text_from_pdf(
        self,
        pdf_path: str,
        language: str = "en",
        options: Optional[Dict[str, Any]] = None,
        max_pages: Optional[int] = None
    ) -> List[Dict[str, Any]]:
        """
        Extract text from a PDF file.

        Args:
            pdf_path: Path to the PDF file
            language: Language code
            options: OCR options
            max_pages: Maximum number of pages to process (None = all)

        Returns:
            List of ExtractedText dictionaries, one per page
        """
        if not PDF_SUPPORT:
            raise RuntimeError("PDF support not available. Install pdf2image: pip install pdf2image")

        options = options or {}

        # Map language codes
        lang_map = {"eng": "en", "spa": "es", "fra": "fr", "deu": "de"}
        lang = lang_map.get(language, language)

        if self.reader is None or lang not in self.current_languages:
            await self.load_model([lang])

        # Convert PDF to images
        loop = asyncio.get_event_loop()
        images = await loop.run_in_executor(
            self.executor,
            lambda: pdf2image.convert_from_path(
                pdf_path,
                dpi=200,
                fmt="png",
                thread_count=4,
                last_page=max_pages
            )
        )

        logger.info(f"Converted PDF to {len(images)} images")

        # Process each page
        results = []
        temp_dir = Path("/tmp/ocr_pages")
        temp_dir.mkdir(exist_ok=True)

        try:
            for i, image in enumerate(images):
                page_num = i + 1
                temp_path = temp_dir / f"page_{uuid.uuid4().hex}.png"

                try:
                    # Save temporary image
                    image.save(str(temp_path), "PNG")

                    # Extract text
                    result = await loop.run_in_executor(
                        self.executor,
                        self._extract_text_sync,
                        str(temp_path),
                        options
                    )

                    result["pageNumber"] = page_num
                    results.append(result)

                    logger.debug(f"Processed PDF page {page_num}/{len(images)}")

                except Exception as e:
                    logger.warning(f"Failed to process PDF page {page_num}: {e}")
                    # Add empty result for failed page
                    results.append({
                        "id": str(uuid.uuid4()),
                        "content": "",
                        "confidence": 0.0,
                        "pageNumber": page_num,
                        "boundingBoxes": [],
                        "language": lang,
                        "processedAt": datetime.now().isoformat(),
                        "error": str(e),
                        "metadata": {
                            "filename": os.path.basename(pdf_path),
                            "size": 0,
                            "mimeType": "application/pdf",
                            "originalPath": pdf_path
                        }
                    })
                finally:
                    # Clean up temp file
                    if temp_path.exists():
                        temp_path.unlink()
        finally:
            # Clean up temp directory if empty
            try:
                temp_dir.rmdir()
            except OSError:
                pass

        return results

    async def extract_text_batch(
        self,
        image_paths: List[str],
        language: str = "en",
        options: Optional[Dict[str, Any]] = None
    ) -> List[Dict[str, Any]]:
        """
        Extract text from multiple images in batch.

        Args:
            image_paths: List of image file paths
            language: Language code
            options: OCR options

        Returns:
            List of ExtractedText dictionaries
        """
        options = options or {}

        # Load model once
        lang_map = {"eng": "en", "spa": "es", "fra": "fr", "deu": "de"}
        lang = lang_map.get(language, language)

        if self.reader is None or lang not in self.current_languages:
            await self.load_model([lang])

        # Process all images
        tasks = [
            self.extract_text(path, language, options)
            for path in image_paths
        ]

        results = await asyncio.gather(*tasks, return_exceptions=True)

        # Handle any exceptions
        processed_results = []
        for i, result in enumerate(results):
            if isinstance(result, Exception):
                logger.error(f"Failed to process {image_paths[i]}: {result}")
                processed_results.append({
                    "id": str(uuid.uuid4()),
                    "content": "",
                    "confidence": 0.0,
                    "boundingBoxes": [],
                    "language": lang,
                    "processedAt": datetime.now().isoformat(),
                    "error": str(result),
                    "metadata": {
                        "filename": os.path.basename(image_paths[i]),
                        "originalPath": image_paths[i]
                    }
                })
            else:
                processed_results.append(result)

        return processed_results

    async def extract_text_from_bytes(
        self,
        image_bytes: bytes,
        filename: str = "image.png",
        language: str = "en",
        options: Optional[Dict[str, Any]] = None
    ) -> Dict[str, Any]:
        """
        Extract text from image bytes (for API uploads).

        Args:
            image_bytes: Raw image bytes
            filename: Original filename
            language: Language code
            options: OCR options

        Returns:
            ExtractedText dictionary
        """
        # Save to temp file
        temp_path = Path(f"/tmp/{uuid.uuid4().hex}_{filename}")

        try:
            temp_path.write_bytes(image_bytes)

            # Check if it's a PDF
            if filename.lower().endswith(".pdf"):
                results = await self.extract_text_from_pdf(
                    str(temp_path), language, options
                )
                # Return first page or combined result
                if len(results) == 1:
                    return results[0]
                else:
                    # Combine all pages
                    combined_content = "\n\n--- Page Break ---\n\n".join(
                        r["content"] for r in results
                    )
                    combined_boxes = []
                    for r in results:
                        combined_boxes.extend(r.get("boundingBoxes", []))

                    avg_confidence = sum(r["confidence"] for r in results) / len(results)

                    return {
                        "id": str(uuid.uuid4()),
                        "content": combined_content,
                        "confidence": avg_confidence,
                        "boundingBoxes": combined_boxes,
                        "language": language,
                        "processedAt": datetime.now().isoformat(),
                        "pageCount": len(results),
                        "pages": results,
                        "metadata": results[0].get("metadata", {})
                    }
            else:
                return await self.extract_text(str(temp_path), language, options)
        finally:
            if temp_path.exists():
                temp_path.unlink()

    def get_supported_languages(self) -> List[Dict[str, str]]:
        """Get list of supported languages."""
        # EasyOCR supported languages
        return [
            {"code": "en", "name": "English"},
            {"code": "es", "name": "Spanish"},
            {"code": "fr", "name": "French"},
            {"code": "de", "name": "German"},
            {"code": "it", "name": "Italian"},
            {"code": "pt", "name": "Portuguese"},
            {"code": "nl", "name": "Dutch"},
            {"code": "pl", "name": "Polish"},
            {"code": "ru", "name": "Russian"},
            {"code": "uk", "name": "Ukrainian"},
            {"code": "ar", "name": "Arabic"},
            {"code": "hi", "name": "Hindi"},
            {"code": "bn", "name": "Bengali"},
            {"code": "th", "name": "Thai"},
            {"code": "vi", "name": "Vietnamese"},
            {"code": "id", "name": "Indonesian"},
            {"code": "ms", "name": "Malay"},
            {"code": "tl", "name": "Tagalog"},
            {"code": "ja", "name": "Japanese"},
            {"code": "ko", "name": "Korean"},
            {"code": "ch_sim", "name": "Chinese Simplified"},
            {"code": "ch_tra", "name": "Chinese Traditional"},
        ]

    def get_status(self) -> Dict[str, Any]:
        """Get OCR service status."""
        return {
            "available": True,
            "device": self.device,
            "gpu_available": torch.cuda.is_available(),
            "gpu_name": torch.cuda.get_device_name(0) if torch.cuda.is_available() else None,
            "model_loaded": self.reader is not None,
            "loaded_languages": self.current_languages,
            "pdf_support": PDF_SUPPORT,
        }
