# CoHOG.py

import numpy as np
from scipy.ndimage import sobel


class CoHOGFeatureExtractor:
    def __init__(self, num_orient=8, pixels_per_cell=(8, 8), offset=(1, 0)):
        self.num_orient = num_orient
        self.pixels_per_cell = pixels_per_cell
        self.offset = offset

    def _orientation_map(self, image):
        gx = sobel(image, axis=1)
        gy = sobel(image, axis=0)

        angles = np.arctan2(gy, gx) % (2 * np.pi)
        bin_width = (2 * np.pi) / self.num_orient

        return np.floor(angles / bin_width).astype(int) % self.num_orient

    def _cell_map(self, orient):
        ph, pw = self.pixels_per_cell
        h, w = orient.shape

        ch, cw = h // ph, w // pw
        cell_map = np.zeros((ch, cw), dtype=int)

        for i in range(ch):
            for j in range(cw):
                patch = orient[i*ph:(i+1)*ph, j*pw:(j+1)*pw]
                hist = np.bincount(patch.ravel(), minlength=self.num_orient)
                cell_map[i, j] = np.argmax(hist)

        return cell_map

    def _co_matrix(self, label_map):
        dy, dx = self.offset
        n = self.num_orient

        co = np.zeros((n, n), dtype=np.float32)

        r_src = slice(max(0, -dy), label_map.shape[0] + min(0, -dy))
        c_src = slice(max(0, -dx), label_map.shape[1] + min(0, -dx))
        r_dst = slice(max(0, dy), label_map.shape[0] + min(0, dy))
        c_dst = slice(max(0, dx), label_map.shape[1] + min(0, dx))

        src = label_map[r_src, c_src].ravel()
        dst = label_map[r_dst, c_dst].ravel()

        for s, d in zip(src, dst):
            co[s, d] += 1

        co /= (co.sum() + 1e-6)
        return co

    def extract(self, image):
        if hasattr(image, "numpy"):
            image = image.numpy()

        image = np.squeeze(image)

        if image.ndim == 3:
            image = image.mean(axis=0)

        orient = self._orientation_map(image)
        cell_map = self._cell_map(orient)
        co = self._co_matrix(cell_map)

        return co.ravel()