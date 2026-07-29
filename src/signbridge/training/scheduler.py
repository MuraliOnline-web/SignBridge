"""
scheduler.py

Production-ready LR-scheduler factory for the SignBridge training pipeline.

Reads all scheduler hyperparameters from the ``scheduler`` section of
configs/training.yaml — no hardcoded values.

Supported schedulers:
    - "ReduceLROnPlateau"  (default)
    - "StepLR"
    - "CosineAnnealingLR"
"""

from __future__ import annotations

import logging
from typing import Any, Dict

import torch.optim as optim
import torch.optim.lr_scheduler as lr_scheduler

logger = logging.getLogger(__name__)


class SchedulerFactory:
    """Factory that creates LR schedulers from a YAML-derived config dict.

    All hyperparameters are read from the ``scheduler`` section of
    ``configs/training.yaml``; nothing is hardcoded.

    Supported scheduler names (case-insensitive):
        - ``"ReduceLROnPlateau"``    — reduce LR when a metric has stopped improving
        - ``"StepLR"``               — decay LR by gamma every step_size epochs
        - ``"CosineAnnealingLR"``    — cosine-annealing warm restarts

    Example config section::

        scheduler:
          name: "ReduceLROnPlateau"
          mode: "min"
          factor: 0.5
          patience: 3
          min_lr: 0.000001
          verbose: true
    """

    @staticmethod
    def get_scheduler(
        optimizer: optim.Optimizer,
        scheduler_cfg: Dict[str, Any],
    ) -> lr_scheduler.LRScheduler:
        """Create and return a learning-rate scheduler.

        Args:
            optimizer:      A configured :class:`torch.optim.Optimizer`.
            scheduler_cfg:  The ``scheduler`` sub-dict from ``configs/training.yaml``.

        Returns:
            A configured :class:`torch.optim.lr_scheduler.LRScheduler`.

        Raises:
            ValueError: If an unsupported scheduler name is specified.
        """
        name: str = str(scheduler_cfg.get("name", "ReduceLROnPlateau")).strip()
        name_lower = name.lower().replace("_", "").replace(" ", "")

        logger.info("SchedulerFactory: name=%s", name)

        if name_lower == "reducelronplateau":
            sched = lr_scheduler.ReduceLROnPlateau(
                optimizer,
                mode=str(scheduler_cfg.get("mode", "min")),
                factor=float(scheduler_cfg.get("factor", 0.5)),
                patience=int(scheduler_cfg.get("patience", 3)),
                min_lr=float(scheduler_cfg.get("min_lr", 1e-6)),
                verbose=bool(scheduler_cfg.get("verbose", True)),
            )
            logger.info(
                "Created ReduceLROnPlateau (factor=%.2f, patience=%d, min_lr=%s)",
                float(scheduler_cfg.get("factor", 0.5)),
                int(scheduler_cfg.get("patience", 3)),
                float(scheduler_cfg.get("min_lr", 1e-6)),
            )
            return sched

        if name_lower == "steplr":
            sched = lr_scheduler.StepLR(
                optimizer,
                step_size=int(scheduler_cfg.get("step_size", 10)),
                gamma=float(scheduler_cfg.get("gamma", 0.1)),
            )
            logger.info(
                "Created StepLR (step_size=%d, gamma=%.2f)",
                int(scheduler_cfg.get("step_size", 10)),
                float(scheduler_cfg.get("gamma", 0.1)),
            )
            return sched

        if name_lower == "cosineannealinglr":
            sched = lr_scheduler.CosineAnnealingLR(
                optimizer,
                T_max=int(scheduler_cfg.get("T_max", 25)),
                eta_min=float(scheduler_cfg.get("eta_min", 0.0)),
            )
            logger.info(
                "Created CosineAnnealingLR (T_max=%d, eta_min=%s)",
                int(scheduler_cfg.get("T_max", 25)),
                float(scheduler_cfg.get("eta_min", 0.0)),
            )
            return sched

        raise ValueError(
            f"Unsupported scheduler: '{name}'. "
            f"Choose from: 'ReduceLROnPlateau', 'StepLR', 'CosineAnnealingLR'."
        )
