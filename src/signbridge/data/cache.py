import numpy as np
from pathlib import Path
from signbridge.constants import CACHE_DIR

class LandmarkCache:
    """Caches extracted landmarks to disk as .npz files."""
    
    @staticmethod
    def save(identifier: str, landmarks: np.ndarray):
        """Saves landmarks array to cache."""
        CACHE_DIR.mkdir(parents=True, exist_ok=True)
        path = CACHE_DIR / f"{identifier}.npz"
        np.savez_compressed(path, landmarks=landmarks)
        
    @staticmethod
    def load(identifier: str) -> np.ndarray | None:
        """Loads landmarks from cache."""
        path = CACHE_DIR / f"{identifier}.npz"
        if not path.exists():
            return None
        data = np.load(path)
        return data['landmarks']
