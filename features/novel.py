import numpy as np
import cv2

class GCSFeatureExtractor:
    def __init__(self, mag_bins=8, ori_bins=8):
        self.mag_bins = mag_bins
        self.ori_bins = ori_bins

    def extract(self, image):
        if hasattr(image, "numpy"):
            image = image.numpy().transpose(1, 2, 0)
        image = np.clip(image, 0, 1)
        img_uint8 = (image * 255).astype(np.uint8)

        # Handle both grayscale and RGB
        if img_uint8.ndim == 2:
            gray = img_uint8.astype(np.float32)
        elif img_uint8.shape[2] == 1:
            gray = img_uint8[:, :, 0].astype(np.float32)
        else:
            gray = cv2.cvtColor(img_uint8, cv2.COLOR_RGB2GRAY).astype(np.float32)

        gx = cv2.Sobel(gray, cv2.CV_32F, 1, 0)
        gy = cv2.Sobel(gray, cv2.CV_32F, 0, 1)
        mag = np.sqrt(gx**2 + gy**2)
        ori = (np.arctan2(gy, gx) + np.pi) / (2 * np.pi)  # [0,1]

        mag_q = np.clip((mag / (mag.max()+1e-6) * self.mag_bins).astype(int), 0, self.mag_bins-1)
        ori_q = np.clip((ori * self.ori_bins).astype(int), 0, self.ori_bins-1)

        MB, OB = self.mag_bins, self.ori_bins
        total_bins = MB * OB

        def pixel_code(m, o): return m * OB + o

        code = pixel_code(mag_q, ori_q)  # (H, W)

        c_h = np.zeros((total_bins, total_bins), dtype=np.float32)
        ci, cj = code[:, :-1].ravel(), code[:, 1:].ravel()
        np.add.at(c_h, (ci, cj), 1)

        c_v = np.zeros((total_bins, total_bins), dtype=np.float32)
        ci, cj = code[:-1, :].ravel(), code[1:, :].ravel()
        np.add.at(c_v, (ci, cj), 1)

        mat = (c_h + c_h.T + c_v + c_v.T)
        feat = mat.flatten()
        feat /= (np.linalg.norm(feat) + 1e-6)
        return feat  # dim = (mag_bins * ori_bins)^2 = 64^2 = 4096... reduce below