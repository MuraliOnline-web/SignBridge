from dataclasses import dataclass
from pathlib import Path

class SignBridgeException(Exception):
    """Base exception for SignBridge project."""
    pass

class DatasetNotFoundError(SignBridgeException):
    """Raised when a requested dataset path does not exist."""
    def __init__(self, path: Path | str):
        super().__init__(f"Dataset not found at path: {path}")

class ConfigurationError(SignBridgeException):
    """Raised when there is an issue with configuration files."""
    def __init__(self, message: str):
        super().__init__(f"Configuration Error: {message}")

class ModelNotSupportedError(SignBridgeException):
    """Raised when an unsupported model architecture is requested."""
    def __init__(self, model_name: str):
        super().__init__(f"Model architecture not supported: {model_name}")
