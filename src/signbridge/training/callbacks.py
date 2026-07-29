import torch
from pathlib import Path
from signbridge.logger import setup_logger

logger = setup_logger(__name__)

class EarlyStopping:
    """Early stopping to stop the training when the loss does not improve after certain epochs."""
    def __init__(self, patience: int = 5, min_delta: float = 0.0):
        self.patience = patience
        self.min_delta = min_delta
        self.counter = 0
        self.best_loss = None
        self.early_stop = False

    def __call__(self, val_loss: float):
        if self.best_loss is None:
            self.best_loss = val_loss
        elif val_loss > self.best_loss - self.min_delta:
            self.counter += 1
            if self.counter >= self.patience:
                self.early_stop = True
        else:
            self.best_loss = val_loss
            self.counter = 0

class CheckpointManager:
    """Manages saving and loading model checkpoints."""
    def __init__(self, save_dir: Path | str):
        self.save_dir = Path(save_dir)
        self.save_dir.mkdir(parents=True, exist_ok=True)
        
    def save_checkpoint(self, state: dict, filename: str = "checkpoint.pth"):
        path = self.save_dir / filename
        torch.save(state, path)
        logger.info(f"Checkpoint saved: {path}")
