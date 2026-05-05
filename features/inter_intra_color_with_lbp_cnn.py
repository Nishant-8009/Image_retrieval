# task6_color.py

import numpy as np
import torch
from features.lbp import LBPFeatureExtractor

class ColorFeatureExtractor:
    """
    fintra = [μR, σR, μG, σG, μB, σB]          — 6-d
    finter = [corr(R,G), corr(G,B), corr(R,B)] — 3-d
    Total  = 9-d (color-only)
    Handles RGB (3-channel) and grayscale (1-channel) images.
    """

    def extract(self, image):
        if hasattr(image, "numpy"):
            img = image.numpy()
        else:
            img = np.array(image)

        # Shape → (C, H, W)
        if img.ndim == 2:               
            img = img[np.newaxis, :, :]
        elif img.ndim == 3 and img.shape[2] in (1, 3):
            img = img.transpose(2, 0, 1)

        C, H, W = img.shape

        if C == 1:
            
            img = np.repeat(img, 3, axis=0)

        R = img[0].ravel().astype(np.float32)
        G = img[1].ravel().astype(np.float32)
        B = img[2].ravel().astype(np.float32)

        # ---- Intra-channel stats ----
        mu_R, sig_R = R.mean(), R.std() + 1e-8
        mu_G, sig_G = G.mean(), G.std() + 1e-8
        mu_B, sig_B = B.mean(), B.std() + 1e-8
        fintra = np.array([mu_R, sig_R, mu_G, sig_G, mu_B, sig_B], dtype=np.float32)

        # ---- Inter-channel correlations ----
        def corr(x, y):
            return np.corrcoef(x, y)[0, 1]

        finter = np.array([corr(R, G), corr(G, B), corr(R, B)], dtype=np.float32)
        finter = np.nan_to_num(finter, nan=0.0)

        feat = np.concatenate([fintra, finter])
        feat /= (np.linalg.norm(feat) + 1e-6)
        return feat


class ColorLBPExtractor:
    """fi = [fColor || fLBP]"""
    def __init__(self):
        self.color = ColorFeatureExtractor()
        self.lbp   = LBPFeatureExtractor()

    def _l2(self, v):
        return v / (np.linalg.norm(v) + 1e-6)

    def extract(self, image):
        fc = self._l2(self.color.extract(image))
        fl = self._l2(self.lbp.extract(image))
        fused = np.concatenate([fc, fl])
        return fused / (np.linalg.norm(fused) + 1e-6)


class ColorCNNExtractor:
    """fi = [fColor || fCNN]"""
    def __init__(self, cnn_extractor):
        self.color = ColorFeatureExtractor()
        self.cnn   = cnn_extractor

    def _l2(self, v):
        return v / (np.linalg.norm(v) + 1e-6)

    def extract(self, image):
        fc = self._l2(self.color.extract(image))
        fv = self._l2(self.cnn.extract(image))
        fused = np.concatenate([fc, fv])
        return fused / (np.linalg.norm(fused) + 1e-6)