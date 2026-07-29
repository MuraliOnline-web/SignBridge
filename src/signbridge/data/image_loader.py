import cv2
import numpy as np
from pathlib import Path
from signbridge.exceptions import SignBridgeException

class ImageLoader:
    """Loads and decodes image files."""
    
    @staticmethod
    def load(file_path: Path | str) -> np.ndarray:
        """Loads an image from the given path."""
        path = str(file_path)
        image = cv2.imread(path)
        if image is None:
            raise SignBridgeException(f"Failed to load image: {path}")
        return cv2.cvtColor(image, cv2.COLOR_BGR2RGB)
