"""
Model Factory for SignBridge architectures.

Provides a unified interface to instantiate static and dynamic neural network models
by name from configuration files. Supports registering custom architecture builders.
"""

import logging
from typing import Callable, Dict, Type, Any
import torch.nn as nn

from signbridge.models.static.mobilenetv3 import MobileNetV3FeatureExtractor
from signbridge.models.static.efficientnet import EfficientNetB0FeatureExtractor
from signbridge.models.static.resnet50 import ResNet50FeatureExtractor

logger = logging.getLogger(__name__)


class ModelFactory:
    """Generic Model Factory for instantiating architecture backbones."""

    _STATIC_MODELS: Dict[str, Type[nn.Module]] = {
        "mobilenetv3": MobileNetV3FeatureExtractor,
        "mobilenetv3_small": MobileNetV3FeatureExtractor,
        "mobilenetv3_asl": MobileNetV3FeatureExtractor,
        "efficientnet": EfficientNetB0FeatureExtractor,
        "efficientnet_b0": EfficientNetB0FeatureExtractor,
        "efficientnetb0": EfficientNetB0FeatureExtractor,
        "resnet50": ResNet50FeatureExtractor,
        "resnet-50": ResNet50FeatureExtractor,
        "resnet": ResNet50FeatureExtractor,
    }

    @classmethod
    def register_model(cls, name: str, model_cls: Type[nn.Module]) -> None:
        """Register a new model architecture class with the factory.

        Args:
            name: Lowercase identifier key for the model.
            model_cls: PyTorch nn.Module class.
        """
        key = name.lower().replace("-", "_")
        cls._STATIC_MODELS[key] = model_cls
        logger.info("Registered model architecture '%s' -> %s", key, model_cls.__name__)

    @classmethod
    def get_model(
        cls,
        model_name: str,
        num_classes: int = 29,
        pretrained: bool = True,
        **kwargs: Any,
    ) -> nn.Module:
        """Instantiate a model architecture by name.

        Args:
            model_name: Architecture key (e.g. 'resnet50', 'efficientnet_b0', 'mobilenetv3_small').
            num_classes: Output dimension / number of target classes.
            pretrained: Whether to load ImageNet pre-trained weights.
            **kwargs: Additional architecture-specific arguments.

        Returns:
            nn.Module: Initialized PyTorch neural network model.

        Raises:
            ValueError: If ``model_name`` is not registered in the factory.
        """
        key = model_name.lower().replace("-", "_")
        
        if key not in cls._STATIC_MODELS:
            supported = sorted(list(set(cls._STATIC_MODELS.keys())))
            raise ValueError(
                f"Unknown model architecture '{model_name}'. "
                f"Supported architectures: {supported}"
            )
            
        model_cls = cls._STATIC_MODELS[key]
        logger.info(
            "Instantiating model '%s' using %s (num_classes=%d, pretrained=%s)",
            model_name,
            model_cls.__name__,
            num_classes,
            pretrained,
        )
        return model_cls(num_classes=num_classes, pretrained=pretrained, **kwargs)

    @classmethod
    def list_supported_models(cls) -> list[str]:
        """Return a sorted list of registered model keys."""
        return sorted(list(set(cls._STATIC_MODELS.keys())))
