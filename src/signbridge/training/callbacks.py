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

    def load_checkpoint(self, filename: str, map_location: str | torch.device = "cpu") -> dict:
        """Load a checkpoint from the managed directory.

        Args:
            filename: Name of the checkpoint file (e.g., ``last_model.pth``).
            map_location: Device to map tensors to during loading.

        Returns:
            dict: The loaded checkpoint state dictionary.

        Raises:
            FileNotFoundError: If the checkpoint file does not exist.
        """
        path = self.save_dir / filename
        if not path.exists():
            raise FileNotFoundError(f"Checkpoint not found: {path}")
        checkpoint = torch.load(path, map_location=map_location)
        logger.info(f"Checkpoint loaded: {path}")
        return checkpoint

    def checkpoint_exists(self, filename: str) -> bool:
        """Check whether a checkpoint file exists in the managed directory.

        Args:
            filename: Name of the checkpoint file.

        Returns:
            bool: True if the file exists.
        """
        return (self.save_dir / filename).exists()
