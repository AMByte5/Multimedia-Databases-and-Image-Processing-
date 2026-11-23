"""Gaussian radius 2 followed by JPEG quality 75; image pixels only."""
import numpy as np
from PIL import Image, ImageFilter
from .DefenseImageUtils import ImageDefense
from .JpegDefense import JpegDefense

class PGDDefense(ImageDefense):
    def apply(self, rgb):
        smoothed = np.array(Image.fromarray(rgb).filter(ImageFilter.GaussianBlur(2)))
        return JpegDefense(75).apply(smoothed)
