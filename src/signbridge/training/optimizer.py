"""
optimizer.py

Production-ready optimizer factory for the SignBridge training pipeline.

Reads all hyperparameters exclusively from configs/training.yaml via a
configuration dictionary — no hardcoded values.

Supported optimizers:
    - "adamw"  (recommended for transfer learning / fine-tuning)
    - "adam"
    - "sgd"
"""

from __future__ import annotations

import logging
from typing import Any, Dict, Iterable

import torch.optim as optim

logger = logging.getLogger(__name__)


class OptimizerFactory:
    """Factory that creates PyTorch optimizers from a YAML-derived config dict.

    All hyperparameters are read from the ``training`` section of
    ``configs/training.yaml``; nothing is hardcoded.

    Supported optimizer names (case-insensitive):
        - ``"adamw"``  — AdamW with decoupled weight-decay (default)
        - ``"adam"``   — Standard Adam
        - ``"sgd"``    — SGD with optional momentum and Nesterov

    Example config section::

        training:
          optimizer: "adamw"
          learning_rate: 0.001
          weight_decay: 0.0001
          momentum: 0.9          # SGD only
    """

    @staticmethod
    def get_optimizer(
        model_params: Iterable,
        training_cfg: Dict[str, Any],
    ) -> optim.Optimizer:
        """Create and return an optimizer from the training config dictionary.

        Args:
            model_params:  Iterable of model parameters (``model.parameters()``).
            training_cfg:  The ``training`` sub-dict from ``configs/training.yaml``.

        Returns:
            A configured :class:`torch.optim.Optimizer` instance.

        Raises:
            ValueError: If an unsupported optimizer name is specified.
        """
        name: str = str(training_cfg.get("optimizer", "adamw")).lower().strip()
        lr: float = float(training_cfg.get("learning_rate", 1e-3))
        weight_decay: float = float(training_cfg.get("weight_decay", 1e-4))
        momentum: float = float(training_cfg.get("momentum", 0.9))

        # AdamW betas / eps are optional — fall back to PyTorch defaults
        betas = tuple(training_cfg.get("betas", (0.9, 0.999)))
        eps: float = float(training_cfg.get("eps", 1e-8))

        logger.info(
            "OptimizerFactory: name=%s  lr=%s  weight_decay=%s",
            name, lr, weight_decay,
        )

        if name == "adamw":
            optimizer = optim.AdamW(
                model_params,
                lr=lr,
                weight_decay=weight_decay,
                betas=betas,
                eps=eps,
            )
            logger.info("Created AdamW optimizer (betas=%s, eps=%s)", betas, eps)
            return optimizer

        if name == "adam":
            optimizer = optim.Adam(
                model_params,
                lr=lr,
                weight_decay=weight_decay,
                betas=betas,
                eps=eps,
            )
            logger.info("Created Adam optimizer")
            return optimizer

        if name == "sgd":
            nesterov: bool = bool(training_cfg.get("nesterov", False))
            optimizer = optim.SGD(
                model_params,
                lr=lr,
                momentum=momentum,
                weight_decay=weight_decay,
                nesterov=nesterov,
            )
            logger.info(
                "Created SGD optimizer (momentum=%s, nesterov=%s)", momentum, nesterov
            )
            return optimizer

        raise ValueError(
            f"Unsupported optimizer: '{name}'. "
            f"Choose from: 'adamw', 'adam', 'sgd'."
        )
