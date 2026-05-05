# lbp.py

import numpy as np
import cv2
from skimage.feature import local_binary_pattern

class LBPFeatureExtractor:
    def __init__(self, radius=1, n_points=8, method='uniform'):
        self.radius = radius
        self.n_points = n_points * radius
        self.method = method

    def extract(self, image):
        """
        Input: image (Tensor or numpy array)
        Output: normalized LBP histogram feature vector
        """

        if hasattr(image, "numpy"):
            image = image.numpy()

        # Handle shapes properly
        if len(image.shape) == 3:
            if image.shape[0] == 1:  # (1, H, W)
                gray = image.squeeze(0)
            elif image.shape[0] == 3:  # (3, H, W)
                image = image.transpose(1, 2, 0)  # → (H, W, 3)
                gray = cv2.cvtColor((image * 255).astype(np.uint8), cv2.COLOR_RGB2GRAY)
            else:
                raise ValueError("Unsupported channel format")

        elif len(image.shape) == 2:  # already grayscale
            gray = image

        else:
            raise ValueError("Invalid image shape")

        gray = (gray * 255).astype(np.uint8)

        if len(gray.shape) != 2:
            raise ValueError("LBP requires 2D grayscale image")

        lbp = local_binary_pattern(
            gray,
            P=self.n_points,
            R=self.radius,
            method=self.method
        )

        bins = int(self.n_points + 2)
        hist, _ = np.histogram(
            lbp.ravel(),
            bins=bins,
            range=(0, bins)
        )

        hist = hist.astype("float")
        hist /= (hist.sum() + 1e-6)

        return hist