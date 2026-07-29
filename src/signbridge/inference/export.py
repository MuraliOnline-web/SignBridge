import torch
from pathlib import Path
from signbridge.logger import setup_logger

logger = setup_logger(__name__)

class ModelExporter:
    """Exports models to ONNX or TorchScript."""
    
    @staticmethod
    def export_onnx(model: torch.nn.Module, dummy_input: torch.Tensor, export_path: Path | str):
        path = str(export_path)
        torch.onnx.export(model, dummy_input, path, export_params=True, opset_version=11, do_constant_folding=True)
        logger.info(f"Model exported to ONNX format at {path}")
