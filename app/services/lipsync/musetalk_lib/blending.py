"""
Face blending/compositing for MuseTalk.
Vendored from MuseTalk utils/blending.py.
Blends generated lower face onto original frame using face-parse mask.
"""
import cv2
import numpy as np
from PIL import Image


def get_crop_box(box, expand):
    """Expand face bounding box by factor around center."""
    x, y, x1, y1 = box
    x_c, y_c = (x + x1) // 2, (y + y1) // 2
    w, h = x1 - x, y1 - y
    s = int(max(w, h) // 2 * expand)
    crop_box = [x_c - s, y_c - s, x_c + s, y_c + s]
    return crop_box, s


def face_seg(image, mode="raw", fp=None):
    """Run face parsing on a PIL image.

    Args:
        image: PIL Image.
        mode: Parsing mode ("raw", "neck", "jaw").
        fp: FaceParsing instance.

    Returns:
        PIL Image mask (0 or 255).
    """
    seg_image = fp(image, mode=mode)
    if seg_image is None:
        return None
    seg_image = seg_image.resize(image.size)
    return seg_image


def get_image_prepare_material(
    image, face_box, upper_boundary_ratio=0.5, expand=1.5, fp=None, mode="raw",
):
    """Prepare blending mask and crop box (computed once per avatar).

    Args:
        image: Original BGR numpy image (full frame).
        face_box: (x, y, x1, y1) face bounding box.
        upper_boundary_ratio: Controls how much of the face is regenerated.
            0.5 = bottom half (mouth/chin region).
        expand: Crop box expansion factor.
        fp: FaceParsing instance.
        mode: Face parsing mode.

    Returns:
        Tuple of (mask_array, crop_box):
        - mask_array: Gaussian-blurred face mask for smooth blending.
        - crop_box: [x_s, y_s, x_e, y_e] expanded crop coordinates.
    """
    body = Image.fromarray(image[:, :, ::-1])  # BGR → RGB PIL

    x, y, x1, y1 = face_box
    crop_box, s = get_crop_box(face_box, expand)
    x_s, y_s, x_e, y_e = crop_box

    face_large = body.crop(crop_box)
    ori_shape = face_large.size

    mask_image = face_seg(face_large, mode=mode, fp=fp)
    if mask_image is None:
        # Fallback: create elliptical mask
        w, h = ori_shape
        mask_array = np.zeros((h, w), dtype=np.uint8)
        cv2.ellipse(
            mask_array, (w // 2, h // 2), (w // 3, h // 3),
            0, 0, 360, 255, -1,
        )
        return mask_array, crop_box

    mask_small = mask_image.crop((x - x_s, y - y_s, x1 - x_s, y1 - y_s))
    mask_image = Image.new("L", ori_shape, 0)
    mask_image.paste(mask_small, (x - x_s, y - y_s, x1 - x_s, y1 - y_s))

    # Keep only the lower portion (mouth/chin region)
    width, height = mask_image.size
    top_boundary = int(height * upper_boundary_ratio)
    modified_mask_image = Image.new("L", ori_shape, 0)
    modified_mask_image.paste(
        mask_image.crop((0, top_boundary, width, height)), (0, top_boundary),
    )

    # Gaussian blur for smooth blending
    blur_kernel_size = int(0.1 * ori_shape[0] // 2 * 2) + 1
    mask_array = cv2.GaussianBlur(
        np.array(modified_mask_image),
        (blur_kernel_size, blur_kernel_size),
        0,
    )
    return mask_array, crop_box


def get_image_blending(image, face, face_box, mask_array, crop_box):
    """Blend generated face onto original image using pre-computed mask.

    This is the fast path called per-frame. The mask_array and crop_box
    are computed once by get_image_prepare_material().

    Args:
        image: Original BGR numpy image (full frame).
        face: Generated face BGR numpy image (256x256).
        face_box: (x, y, x1, y1) face bounding box.
        mask_array: Pre-computed blending mask.
        crop_box: [x_s, y_s, x_e, y_e] expanded crop coordinates.

    Returns:
        BGR numpy image with generated face blended in.
    """
    body = Image.fromarray(image[:, :, ::-1])  # BGR → RGB PIL
    face = Image.fromarray(face[:, :, ::-1])

    x, y, x1, y1 = face_box
    x_s, y_s, x_e, y_e = crop_box
    face_large = body.crop(crop_box)

    mask_image = Image.fromarray(mask_array).convert("L")
    face_large.paste(face, (x - x_s, y - y_s, x1 - x_s, y1 - y_s))
    body.paste(face_large, crop_box[:2], mask_image)

    body = np.array(body)
    return body[:, :, ::-1]  # RGB → BGR


def blend_faces_batched(
    background_frames, generated_faces, face_box, mask_array, crop_box,
):
    """Batch-blend generated faces onto background frames using numpy.

    Replaces per-frame PIL get_image_blending with vectorized numpy ops.
    ~10-20x faster for 1500 frames: avoids PIL Image.fromarray/crop/paste
    conversions and works on raw numpy arrays directly.

    Args:
        background_frames: List of BGR numpy images (full frames).
        generated_faces: List of BGR numpy images (256x256 from VAE).
        face_box: (x, y, x1, y1) face bounding box.
        mask_array: Pre-computed blending mask (H_crop, W_crop) uint8.
        crop_box: [x_s, y_s, x_e, y_e] expanded crop coordinates.

    Returns:
        List of BGR numpy images with faces blended in.
    """
    x, y, x1, y1 = face_box
    x_s, y_s, x_e, y_e = crop_box
    crop_h, crop_w = y_e - y_s, x_e - x_s

    # Pre-compute mask as float32 [crop_h, crop_w, 1] normalized to [0, 1]
    mask_f = mask_array.astype(np.float32) / 255.0
    if mask_f.ndim == 2:
        mask_f = mask_f[:, :, np.newaxis]  # [H, W] -> [H, W, 1]

    # Face paste offset within crop region
    fx, fy = x - x_s, y - y_s
    fw, fh = x1 - x, y1 - y

    results = []
    for i in range(len(generated_faces)):
        frame = background_frames[i] if i < len(background_frames) else background_frames[-1]
        result = frame.copy()

        # Extract crop ROI from frame (clamp to frame bounds)
        fh_frame, fw_frame = frame.shape[:2]
        cx_s = max(x_s, 0)
        cy_s = max(y_s, 0)
        cx_e = min(x_e, fw_frame)
        cy_e = min(y_e, fh_frame)

        # ROI within the crop_box coordinate system
        roi_x_s = cx_s - x_s
        roi_y_s = cy_s - y_s
        roi_x_e = cx_e - x_s
        roi_y_e = cy_e - y_s

        # Get the crop region from the frame
        crop_region = result[cy_s:cy_e, cx_s:cx_e].astype(np.float32)

        # Paste generated face into a copy of the crop region
        face = generated_faces[i]
        if face.shape[0] != fh or face.shape[1] != fw:
            face = cv2.resize(face, (fw, fh), interpolation=cv2.INTER_LANCZOS4)

        # Create modified crop with face pasted in
        modified_crop = crop_region.copy()
        # Compute paste region within the ROI (handle edge clipping)
        paste_y_s = max(fy, roi_y_s) - roi_y_s
        paste_y_e = min(fy + fh, roi_y_e) - roi_y_s
        paste_x_s = max(fx, roi_x_s) - roi_x_s
        paste_x_e = min(fx + fw, roi_x_e) - roi_x_s
        face_y_s = max(roi_y_s - fy, 0)
        face_y_e = face_y_s + (paste_y_e - paste_y_s)
        face_x_s = max(roi_x_s - fx, 0)
        face_x_e = face_x_s + (paste_x_e - paste_x_s)
        if paste_y_e > paste_y_s and paste_x_e > paste_x_s:
            modified_crop[paste_y_s:paste_y_e, paste_x_s:paste_x_e] = face[
                face_y_s:face_y_e, face_x_s:face_x_e
            ].astype(np.float32)

        # Alpha blend: result = crop * (1 - mask) + modified_crop * mask
        mask_roi = mask_f[roi_y_s:roi_y_e, roi_x_s:roi_x_e]
        blended = crop_region * (1.0 - mask_roi) + modified_crop * mask_roi
        result[cy_s:cy_e, cx_s:cx_e] = np.clip(blended, 0, 255).astype(np.uint8)

        results.append(result)

    return results
