import torch
from pathlib import Path
from signbridge.logger import setup_logger
from signbridge.exceptions import SignBridgeException

logger = setup_logger(__name__)

class ModelLoader:
    """Loads trained models for inference."""
    
    @staticmethod
    def load_weights(model: torch.nn.Module, weights_path: Path | str, device: str = "cpu") -> torch.nn.Module:
        path = Path(weights_path)
        if not path.exists():
            raise SignBridgeException(f"Weights file not found: {path}")
            
        logger.info(f"Loading weights from {path}")
        state_dict = torch.load(path, map_location=device)
        model.load_state_dict(state_dict)
        model.to(device)
        model.eval()
        return model
