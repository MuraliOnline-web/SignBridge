import cv2
import numpy as np
from typing import List
from pathlib import Path
from signbridge.exceptions import SignBridgeException

class VideoLoader:
    """Loads and decodes video files into frames."""
    
    @staticmethod
    def load(file_path: Path | str) -> List[np.ndarray]:
        """Loads a video and returns a list of RGB frames."""
        path = str(file_path)
        cap = cv2.VideoCapture(path)
        if not cap.isOpened():
            raise SignBridgeException(f"Failed to open video: {path}")
            
        frames = []
        while True:
            ret, frame = cap.read()
            if not ret:
                break
            frames.append(cv2.cvtColor(frame, cv2.COLOR_BGR2RGB))
        cap.release()
        return frames
