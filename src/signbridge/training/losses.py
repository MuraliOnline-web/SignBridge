"""
losses.py

Production-ready loss function factory for the SignBridge training pipeline.

Reads ``label_smoothing`` from configs/training.yaml — no hardcoded values.

Supported loss functions:
    - "crossentropy"  (default) — with optional label smoothing
"""

from __future__ import annotations

import logging
from typing import Any, Dict

import torch.nn as nn

logger = logging.getLogger(__name__)


class LossFactory:
    """Factory that creates loss functions from a YAML-derived config dict.

    All hyperparameters are read from the ``training`` section of
    ``configs/training.yaml``; nothing is hardcoded.

    Supported loss names (case-insensitive):
        - ``"crossentropy"`` — :class:`torch.nn.CrossEntropyLoss` with optional
          label smoothing read from the training config.

    Example config section::

        training:
          label_smoothing: 0.1    # 0.0 → standard CrossEntropyLoss

    Note:
        ``nn.CrossEntropyLoss(label_smoothing=...)`` was introduced in
        PyTorch 1.10. This implementation is fully compatible with Python 3.11.9
        and the installed PyTorch 2.x build.
    """

    @staticmethod
    def get_loss(
        name: str = "crossentropy",
        training_cfg: Dict[str, Any] | None = None,
    ) -> nn.Module:
        """Create and return a loss function.

        Args:
            name:          Loss function identifier (case-insensitive).
                           Currently supported: ``"crossentropy"``.
            training_cfg:  The ``training`` sub-dict from ``configs/training.yaml``.
                           When ``None``, falls back to standard CrossEntropyLoss
                           (``label_smoothing=0.0``).

        Returns:
            A configured :class:`torch.nn.Module` loss function.

        Raises:
            ValueError: If an unsupported loss name is specified.
        """
        loss_name = name.lower().strip()

        if loss_name == "crossentropy":
            label_smoothing: float = 0.0

            if training_cfg is not None:
                raw = training_cfg.get("label_smoothing", 0.0)
                label_smoothing = float(raw) if raw is not None else 0.0
                # Guard: label_smoothing must be in [0.0, 1.0)
                if not (0.0 <= label_smoothing < 1.0):
                    logger.warning(
                        "label_smoothing=%.4f is outside [0.0, 1.0). "
                        "Falling back to 0.0.",
                        label_smoothing,
                    )
                    label_smoothing = 0.0

            loss_fn = nn.CrossEntropyLoss(label_smoothing=label_smoothing)
            logger.info(
                "LossFactory: CrossEntropyLoss(label_smoothing=%.4f)", label_smoothing
            )
            return loss_fn

        raise ValueError(
            f"Unsupported loss function: '{name}'. "
            f"Choose from: 'crossentropy'."
        )
