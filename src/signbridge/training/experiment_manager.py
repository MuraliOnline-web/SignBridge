"""
ExperimentManager — Unique experiment directory management for training runs.

Every training run creates a unique timestamped directory under:
    saved_models/static/{model_name}/run_{YYYYMMDD_HHMMSS}/

This guarantees that checkpoints from previous runs are NEVER overwritten.
Resuming training is scoped exclusively to a specific experiment directory.

Usage:
    manager = ExperimentManager(base_dir="saved_models/static", model_name="EfficientNetB0")
    # Creates: saved_models/static/EfficientNetB0/run_20260804_191500/

    # To resume an existing experiment:
    manager = ExperimentManager(
        base_dir="saved_models/static",
        model_name="EfficientNetB0",
        resume_experiment_id="run_20260804_191500"
    )
"""

import csv
import json
import shutil
import yaml
import logging
from datetime import datetime
from pathlib import Path
from typing import Any, Dict, List, Optional

from signbridge.training.callbacks import CheckpointManager

logger = logging.getLogger(__name__)


class ExperimentManager:
    """Manages unique experiment directories to prevent checkpoint collisions.

    Each training run gets an isolated directory containing:
        - best_model.pth          (best validation checkpoint)
        - last_model.pth          (latest epoch checkpoint)
        - metrics.json            (final test-set metrics)
        - history.csv             (per-epoch training history)
        - training_config.yaml    (frozen config snapshot)
        - training.log            (run-specific log file)
        - tensorboard/            (TensorBoard event files)

    Attributes:
        base_dir: Root directory for all model checkpoints (e.g., ``saved_models/static``).
        model_name: Architecture identifier (e.g., ``EfficientNetB0``).
        experiment_id: Unique run identifier (e.g., ``run_20260804_191500``).
        experiment_dir: Full path to the experiment directory.
    """

    _TIMESTAMP_FORMAT: str = "%Y%m%d_%H%M%S"
    _RUN_PREFIX: str = "run_"

    def __init__(
        self,
        base_dir: str | Path,
        model_name: str,
        resume_experiment_id: Optional[str] = None,
    ) -> None:
        """Initialise the experiment manager.

        Args:
            base_dir: Root directory for model checkpoints.
            model_name: Architecture name used as a subdirectory.
            resume_experiment_id: If provided, resume an existing experiment.
                Use ``"latest"`` to automatically find the most recent run.
                Use an explicit ID like ``"run_20260804_191500"`` for a specific run.
                Use ``None`` for a fresh experiment.

        Raises:
            FileNotFoundError: If ``resume_experiment_id`` points to a non-existent
                experiment directory.
        """
        self._base_dir = Path(base_dir)
        self._model_name = model_name
        self._model_dir = self._base_dir / model_name

        if resume_experiment_id is not None:
            self._experiment_id = self._resolve_resume_id(resume_experiment_id)
            self._experiment_dir = self._model_dir / self._experiment_id
            if not self._experiment_dir.exists():
                raise FileNotFoundError(
                    f"Cannot resume experiment: directory not found at "
                    f"{self._experiment_dir}"
                )
            logger.info(
                "Resuming experiment '%s' at %s",
                self._experiment_id,
                self._experiment_dir,
            )
        else:
            timestamp = datetime.now().strftime(self._TIMESTAMP_FORMAT)
            self._experiment_id = f"{self._RUN_PREFIX}{timestamp}"
            self._experiment_dir = self._model_dir / self._experiment_id
            self._experiment_dir.mkdir(parents=True, exist_ok=True)
            logger.info(
                "Created new experiment '%s' at %s",
                self._experiment_id,
                self._experiment_dir,
            )

    # -----------------------------------------------------------------
    # Properties
    # -----------------------------------------------------------------

    @property
    def experiment_dir(self) -> Path:
        """Full path to the experiment directory."""
        return self._experiment_dir

    @property
    def experiment_id(self) -> str:
        """Unique experiment identifier string."""
        return self._experiment_id

    @property
    def model_name(self) -> str:
        """Model architecture name."""
        return self._model_name

    @property
    def model_dir(self) -> Path:
        """Parent directory containing all runs for this model."""
        return self._model_dir

    @property
    def figures_dir(self) -> Path:
        """Return path to figures directory inside the experiment directory."""
        fig_dir = self._experiment_dir / "figures"
        fig_dir.mkdir(parents=True, exist_ok=True)
        return fig_dir

    def get_experiment_name(self, dataset_name: str = "asl") -> str:
        """Dynamically generate a standardized experiment name from model and dataset names."""
        clean_ds = dataset_name.lower().replace(" ", "_")
        clean_model = self._model_name.lower().replace("-", "_")
        return f"{clean_model}_{clean_ds}_baseline"

    # -----------------------------------------------------------------
    # Checkpoint Integration & Resume Safety
    # -----------------------------------------------------------------

    def validate_checkpoint_safety(self, checkpoint_data: Dict[str, Any]) -> bool:
        """Verify checkpoint compatibility before resuming.

        Args:
            checkpoint_data: Loaded checkpoint dictionary.

        Returns:
            bool: True if checkpoint is safe to resume.

        Raises:
            ValueError: If architecture or metadata mismatch is detected.
        """
        ckpt_model = checkpoint_data.get("model_name")
        if not ckpt_model:
            raise ValueError(
                f"Resume safety violation: Checkpoint is missing 'model_name' metadata "
                f"and cannot be verified for model '{self._model_name}'!"
            )
        if ckpt_model.lower() != self._model_name.lower():
            raise ValueError(
                f"Resume safety violation: Checkpoint model '{ckpt_model}' does not "
                f"match current experiment model '{self._model_name}'!"
            )
        return True

    def get_checkpoint_manager(self) -> CheckpointManager:
        """Return a CheckpointManager scoped to this experiment directory.

        Returns:
            CheckpointManager: Manager whose ``save_dir`` is ``self.experiment_dir``.
        """
        return CheckpointManager(save_dir=self._experiment_dir)

    # -----------------------------------------------------------------
    # TensorBoard
    # -----------------------------------------------------------------

    def get_tensorboard_dir(self) -> Path:
        """Return a TensorBoard log directory inside the experiment.

        Returns:
            Path: Directory for TensorBoard event files.
        """
        tb_dir = self._experiment_dir / "tensorboard"
        tb_dir.mkdir(parents=True, exist_ok=True)
        return tb_dir

    # -----------------------------------------------------------------
    # Logging
    # -----------------------------------------------------------------

    def get_log_file_path(self) -> Path:
        """Return path for a run-specific training log file.

        Returns:
            Path: Path to ``training.log`` inside the experiment directory.
        """
        return self._experiment_dir / "training.log"

    # -----------------------------------------------------------------
    # Config Snapshot
    # -----------------------------------------------------------------

    def save_config_snapshot(self, config: Dict[str, Any]) -> Path:
        """Save a frozen copy of the training configuration.

        This preserves the exact hyperparameters used for this run,
        making experiments fully reproducible.

        Args:
            config: The parsed training configuration dictionary.

        Returns:
            Path: Path to the saved YAML snapshot.
        """
        snapshot_path = self._experiment_dir / "training_config.yaml"
        with open(snapshot_path, "w", encoding="utf-8") as f:
            yaml.dump(config, f, default_flow_style=False, sort_keys=False)
        logger.info("Config snapshot saved: %s", snapshot_path)
        return snapshot_path

    # -----------------------------------------------------------------
    # Metrics & History
    # -----------------------------------------------------------------

    def save_metrics(self, metrics: Dict[str, Any]) -> Path:
        """Save final evaluation metrics as JSON.

        Args:
            metrics: Dictionary of metric names to values.

        Returns:
            Path: Path to the saved ``metrics.json``.
        """
        metrics_path = self._experiment_dir / "metrics.json"
        with open(metrics_path, "w", encoding="utf-8") as f:
            json.dump(metrics, f, indent=4)
        logger.info("Metrics saved: %s", metrics_path)
        return metrics_path

    def save_history(self, history: List[Dict[str, Any]]) -> Path:
        """Save per-epoch training history as CSV.

        Args:
            history: List of dictionaries, one per epoch, containing
                training/validation metrics.

        Returns:
            Path: Path to the saved ``history.csv``.
        """
        history_path = self._experiment_dir / "history.csv"
        if not history:
            logger.warning("Empty history — skipping CSV write.")
            return history_path

        fieldnames = list(history[0].keys())
        with open(history_path, "w", newline="", encoding="utf-8") as f:
            writer = csv.DictWriter(f, fieldnames=fieldnames)
            writer.writeheader()
            writer.writerows(history)
        logger.info("Training history saved: %s", history_path)
        return history_path

    # -----------------------------------------------------------------
    # Resume Helpers
    # -----------------------------------------------------------------

    def _resolve_resume_id(self, resume_id: str) -> str:
        """Resolve the resume experiment ID.

        Args:
            resume_id: Either ``"latest"`` or an explicit run ID.

        Returns:
            str: The resolved experiment ID.

        Raises:
            FileNotFoundError: If ``"latest"`` is requested but no runs exist.
        """
        if resume_id.lower() == "latest":
            latest = self.find_latest_run(self._base_dir, self._model_name)
            if latest is None:
                raise FileNotFoundError(
                    f"No existing runs found for model '{self._model_name}' "
                    f"under '{self._model_dir}'. Cannot resume 'latest'."
                )
            return latest
        return resume_id

    @staticmethod
    def find_latest_run(base_dir: str | Path, model_name: str) -> Optional[str]:
        """Find the most recent run directory for a given model.

        Scans ``{base_dir}/{model_name}/`` for directories matching
        the ``run_YYYYMMDD_HHMMSS`` pattern and returns the latest one.

        Args:
            base_dir: Root checkpoint directory.
            model_name: Model architecture name.

        Returns:
            Optional[str]: The experiment ID of the latest run, or ``None``
                if no runs exist.
        """
        model_dir = Path(base_dir) / model_name
        if not model_dir.exists():
            return None

        run_dirs = sorted(
            [
                d.name
                for d in model_dir.iterdir()
                if d.is_dir() and d.name.startswith(ExperimentManager._RUN_PREFIX)
            ]
        )
        return run_dirs[-1] if run_dirs else None

    @staticmethod
    def list_experiments(base_dir: str | Path, model_name: str) -> List[str]:
        """List all experiment IDs for a given model.

        Args:
            base_dir: Root checkpoint directory.
            model_name: Model architecture name.

        Returns:
            List[str]: Sorted list of experiment IDs (oldest first).
        """
        model_dir = Path(base_dir) / model_name
        if not model_dir.exists():
            return []

        return sorted(
            [
                d.name
                for d in model_dir.iterdir()
                if d.is_dir() and d.name.startswith(ExperimentManager._RUN_PREFIX)
            ]
        )
