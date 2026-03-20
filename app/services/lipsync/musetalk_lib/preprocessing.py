"""
Face detection and preprocessing using MediaPipe.
Replaces DWPose/mmpose from original MuseTalk (avoids mmlab dependencies).
"""
import cv2
import numpy as np
from loguru import logger


class FacePreprocessor:
    """Face detection and bounding box extraction using MediaPipe Face Mesh."""

    def __init__(self):
        import mediapipe as mp

        self.face_mesh = mp.solutions.face_mesh.FaceMesh(
            static_image_mode=True,
            max_num_faces=1,
            refine_landmarks=True,
            min_detection_confidence=0.5,
        )
        # Low-confidence detector for difficult images (full-body, small faces)
        self._face_mesh_low = mp.solutions.face_mesh.FaceMesh(
            static_image_mode=True,
            max_num_faces=1,
            refine_landmarks=True,
            min_detection_confidence=0.2,
        )
        self._last_face_box = None

    def detect_face(self, image):
        """Detect face and return bounding box (x, y, x1, y1).

        Uses multi-crop retry with upscaling for full-body images where
        the face is too small for MediaPipe's internal 192x192 detector.

        Args:
            image: BGR numpy image.

        Returns:
            Tuple (x, y, x1, y1) bounding box around the face.
        """
        h, w = image.shape[:2]

        # Attempt 1: full image
        box = self._detect_in_region(image, h, w, 0, 0)

        # Attempt 2: upper crop (top 60%, center 80%)
        if box is None:
            ct, cb = 0, int(h * 0.6)
            cl, cr = int(w * 0.1), int(w * 0.9)
            if cb > 100 and (cr - cl) > 100:
                logger.debug(f"Face not found in full image ({w}x{h}), retrying on upper crop")
                box = self._detect_in_region(image[ct:cb, cl:cr], h, w, cl, ct)

        # Attempt 3: head-only crop (top 30%, center 50%)
        if box is None:
            ct, cb = 0, int(h * 0.30)
            cl, cr = int(w * 0.25), int(w * 0.75)
            if cb > 50 and (cr - cl) > 50:
                logger.debug("Retrying on head-only crop")
                box = self._detect_in_region(image[ct:cb, cl:cr], h, w, cl, ct)

        # Attempt 4: upper-third full width
        if box is None:
            cb = int(h * 0.40)
            if cb > 50:
                logger.debug("Retrying on upper-third full-width")
                box = self._detect_in_region(image[0:cb, :], h, w, 0, 0)

        # Attempt 5: low-confidence (0.2) retry on head-only crop
        if box is None:
            ct, cb = 0, int(h * 0.35)
            cl, cr = int(w * 0.2), int(w * 0.8)
            if cb > 50 and (cr - cl) > 50:
                logger.debug("Retrying with low-confidence detector on head crop")
                box = self._detect_in_region(
                    image[ct:cb, cl:cr], h, w, cl, ct,
                    face_mesh=self._face_mesh_low,
                )

        if box is not None:
            self._last_face_box = box
            return box

        # Fallback: use last known box or centered default
        if self._last_face_box is not None:
            logger.debug("No face detected, using last known box")
            return self._last_face_box

        margin_x = int(w * 0.15)
        margin_y = int(h * 0.1)
        box = (margin_x, margin_y, w - margin_x, h - margin_y)
        logger.debug(f"No face detected, using fallback box: {box}")
        return box

    def _detect_in_region(self, region, orig_h, orig_w, x_offset, y_offset, face_mesh=None):
        """Run MediaPipe on a region and map results to original image coords.

        Upscales small regions (< 640px) so MediaPipe's internal detector
        has enough pixels to find the face in full-body crops.

        Args:
            face_mesh: Optional FaceMesh instance (e.g. low-confidence detector).
                Defaults to self.face_mesh.

        Returns:
            (x, y, x1, y1) in original image coords, or None.
        """
        if face_mesh is None:
            face_mesh = self.face_mesh

        rh, rw = region.shape[:2]

        # Upscale small crops for detection
        if max(rh, rw) < 640:
            scale = 640 / max(rh, rw)
            det_img = cv2.resize(
                region, (int(rw * scale), int(rh * scale)),
                interpolation=cv2.INTER_LANCZOS4,
            )
        elif max(rh, rw) > 1280:
            scale = 1280 / max(rh, rw)
            det_img = cv2.resize(
                region, (int(rw * scale), int(rh * scale)),
                interpolation=cv2.INTER_AREA,
            )
        else:
            det_img = region

        rgb = cv2.cvtColor(det_img, cv2.COLOR_BGR2RGB)
        results = face_mesh.process(rgb)

        if not results.multi_face_landmarks:
            return None

        landmarks = results.multi_face_landmarks[0]
        # Map back to original image coordinates
        xs = [int(lm.x * rw) + x_offset for lm in landmarks.landmark]
        ys = [int(lm.y * rh) + y_offset for lm in landmarks.landmark]

        x_min = max(0, min(xs))
        y_min = max(0, min(ys))
        x_max = min(orig_w, max(xs))
        y_max = min(orig_h, max(ys))

        # Add small padding
        pad_x = int((x_max - x_min) * 0.05)
        pad_y = int((y_max - y_min) * 0.05)
        x_min = max(0, x_min - pad_x)
        y_min = max(0, y_min - pad_y)
        x_max = min(orig_w, x_max + pad_x)
        y_max = min(orig_h, y_max + pad_y)

        return (x_min, y_min, x_max, y_max)

    def crop_face(self, image, face_box, target_size=256):
        """Crop and resize face region to target_size x target_size.

        Args:
            image: BGR numpy image.
            face_box: (x, y, x1, y1) bounding box.
            target_size: Output size (square).

        Returns:
            Cropped and resized face image.
        """
        x, y, x1, y1 = face_box
        face = image[y:y1, x:x1]
        face = cv2.resize(face, (target_size, target_size), interpolation=cv2.INTER_LANCZOS4)
        return face
