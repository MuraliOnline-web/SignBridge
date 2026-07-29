import cv2
import numpy as np
from typing import Tuple

class ImagePreprocessor:
    """Handles image resizing and normalization."""
    
    def __init__(self, target_size: Tuple[int, int] = (224, 224), normalize: bool = True):
        self.target_size = target_size
        self.normalize = normalize
        
    def process(self, image: np.ndarray) -> np.ndarray:
        """Resizes and normalizes a single image."""
        resized = cv2.resize(image, self.target_size)
        if self.normalize:
            resized = resized.astype(np.float32) / 255.0
        return resized
