"""
Face parsing module using BiSeNet for face segmentation.
Vendored from MuseTalk face_parsing/__init__.py with configurable model paths.
"""
import cv2
import numpy as np
import torch
import torchvision.transforms as transforms
from PIL import Image

from .bisenet_model import BiSeNet


class FaceParsing:
    """Face segmentation using BiSeNet (19-class parsing).

    Labels: 0=bg, 1=face, 2=l_brow, 3=r_brow, 4=l_eye, 5=r_eye,
    6=glasses, 7=l_ear, 8=r_ear, 9=earring, 10=nose, 11=mouth,
    12=u_lip, 13=l_lip, 14=neck, 15=necklace, 16=cloth, 17=hair, 18=hat
    """

    def __init__(self, bisenet_path, resnet_path, device=None):
        self.device = device or torch.device(
            "cuda" if torch.cuda.is_available() else "cpu"
        )
        self.net = BiSeNet(resnet_path, n_classes=19)
        state_dict = torch.load(bisenet_path, map_location=self.device, weights_only=False)
        self.net.load_state_dict(state_dict)
        self.net.to(self.device)
        self.net.eval()

        self.preprocess = transforms.Compose([
            transforms.ToTensor(),
            transforms.Normalize((0.485, 0.456, 0.406), (0.229, 0.224, 0.225)),
        ])

        # Morphological kernels for jaw mode (from official MuseTalk)
        cone_height = 21
        tail_height = 12
        total_size = cone_height + tail_height
        kernel = np.zeros((total_size, total_size), dtype=np.uint8)
        center_x = total_size // 2
        for row in range(cone_height):
            if row < cone_height // 2:
                continue
            width = int(2 * (row - cone_height // 2) + 1)
            start = int(center_x - (width // 2))
            end = int(center_x + (width // 2) + 1)
            kernel[row, start:end] = 1
        if cone_height > 0:
            base_width = int(kernel[cone_height - 1].sum())
        else:
            base_width = 1
        for row in range(cone_height, total_size):
            start = max(0, int(center_x - (base_width // 2)))
            end = min(total_size, int(center_x + (base_width // 2) + 1))
            kernel[row, start:end] = 1
        self.kernel = kernel

        self.cheek_kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (35, 3))
        self.cheek_mask = self._create_cheek_mask()

    def _create_cheek_mask(self, left_cheek_width=80, right_cheek_width=80):
        mask = np.zeros((512, 512), dtype=np.uint8)
        center = 256
        cv2.rectangle(mask, (0, 0), (center - left_cheek_width, 512), 255, -1)
        cv2.rectangle(mask, (center + right_cheek_width, 0), (512, 512), 255, -1)
        return mask

    def __call__(self, image, size=(512, 512), mode="raw"):
        if isinstance(image, str):
            image = Image.open(image)

        with torch.no_grad():
            image = image.resize(size, Image.Resampling.BILINEAR)
            img = self.preprocess(image)
            img = torch.unsqueeze(img, 0).to(self.device)
            out = self.net(img)[0]
            parsing = out.squeeze(0).cpu().numpy().argmax(0)

            if mode == "neck":
                parsing[np.isin(parsing, [1, 11, 12, 13, 14])] = 255
                parsing[np.where(parsing != 255)] = 0
            elif mode == "jaw":
                face_region = (np.isin(parsing, [1]) * 255).astype(np.uint8)
                original_dilated = cv2.dilate(face_region, self.kernel, iterations=1)
                eroded = cv2.erode(original_dilated, self.cheek_kernel, iterations=2)
                face_region = cv2.bitwise_and(eroded, self.cheek_mask)
                face_region = cv2.bitwise_or(
                    face_region,
                    cv2.bitwise_and(original_dilated, ~self.cheek_mask),
                )
                parsing[(face_region == 255) & (~np.isin(parsing, [10]))] = 255
                parsing[np.isin(parsing, [11, 12, 13])] = 255
                parsing[np.where(parsing != 255)] = 0
            else:
                # raw mode
                parsing[np.isin(parsing, [1, 11, 12, 13])] = 255
                parsing[np.where(parsing != 255)] = 0

        return Image.fromarray(parsing.astype(np.uint8))
