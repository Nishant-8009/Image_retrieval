# CoLLAGe.py

import numpy as np
from scipy.ndimage import sobel
from skimage.util import img_as_float
import warnings


def _gradient_orientation(image, num_bins=8):
    gx = sobel(image, axis=1)
    gy = sobel(image, axis=0)

    angles = np.arctan2(gy, gx) % (2 * np.pi)
    bin_width = (2 * np.pi) / num_bins

    return np.floor(angles / bin_width).astype(int) % num_bins


class CoLLAGeFeatureExtractor:
    def __init__(self, radius=3, num_orient=8, offset=(1, 0)):
        self.radius = radius
        self.num_orient = num_orient
        self.offset = offset

    def _dominant_orientation(self, orientation_map):
        r = self.radius
        padded = np.pad(orientation_map, r, mode='reflect')

        out = np.zeros_like(orientation_map)

        for i in range(out.shape[0]):
            for j in range(out.shape[1]):
                patch = padded[i:i + 2*r + 1, j:j + 2*r + 1]
                hist = np.bincount(patch.ravel(), minlength=self.num_orient)
                out[i, j] = np.argmax(hist)

        return out

    def _glcm(self, label_map):
        dy, dx = self.offset
        n = self.num_orient

        glcm = np.zeros((n, n), dtype=np.float32)

        r_src = slice(max(0, -dy), label_map.shape[0] + min(0, -dy))
        c_src = slice(max(0, -dx), label_map.shape[1] + min(0, -dx))
        r_dst = slice(max(0, dy), label_map.shape[0] + min(0, dy))
        c_dst = slice(max(0, dx), label_map.shape[1] + min(0, dx))

        src = label_map[r_src, c_src].ravel()
        dst = label_map[r_dst, c_dst].ravel()

        for s, d in zip(src, dst):
            glcm[s, d] += 1

        glcm += glcm.T
        glcm /= (glcm.sum() + 1e-6)

        return glcm

    def extract(self, image):
        # ---- tensor → numpy ----
        if hasattr(image, "numpy"):
            image = image.numpy()

        image = np.squeeze(image)

        if image.ndim == 3:
            image = image.mean(axis=0)

        image = img_as_float(image)

        orient = _gradient_orientation(image, self.num_orient)
        dominant = self._dominant_orientation(orient)
        glcm = self._glcm(dominant)

        return glcm.ravel()