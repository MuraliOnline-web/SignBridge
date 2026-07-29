import numpy as np
from typing import List
from signbridge.data.video_loader import VideoLoader

class FrameExtractor:
    """Extracts a fixed number of frames from a video."""
    
    def __init__(self, num_frames: int = 30):
        self.num_frames = num_frames
        
    def extract_uniform(self, video_path: str) -> List[np.ndarray]:
        """Extracts frames uniformly spaced."""
        frames = VideoLoader.load(video_path)
        total_frames = len(frames)
        if total_frames == 0:
            return []
            
        indices = np.linspace(0, total_frames - 1, self.num_frames, dtype=int)
        return [frames[i] for i in indices]
