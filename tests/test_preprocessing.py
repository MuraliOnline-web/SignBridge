import pytest
import numpy as np
from signbridge.data.preprocessing import ImagePreprocessor
from signbridge.data.frame_extractor import FrameExtractor

def test_image_preprocessor():
    dummy_image = np.random.randint(0, 256, (300, 300, 3), dtype=np.uint8)
    preprocessor = ImagePreprocessor(target_size=(224, 224), normalize=True)
    processed = preprocessor.process(dummy_image)
    
    assert processed.shape == (224, 224, 3)
    assert processed.dtype == np.float32
    assert processed.max() <= 1.0

def test_frame_extractor_empty_video(monkeypatch):
    # Mock VideoLoader to return empty frames
    monkeypatch.setattr("signbridge.data.video_loader.VideoLoader.load", lambda x: [])
    extractor = FrameExtractor(num_frames=10)
    frames = extractor.extract_uniform("dummy.mp4")
    assert len(frames) == 0
