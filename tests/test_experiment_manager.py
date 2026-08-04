"""Unit tests for ExperimentManager."""

import json
import shutil
import tempfile
from pathlib import Path

import pytest

from signbridge.training.experiment_manager import ExperimentManager


@pytest.fixture
def tmp_base_dir(tmp_path: Path) -> Path:
    """Provide a temporary base directory for experiments."""
    base = tmp_path / "saved_models" / "static"
    base.mkdir(parents=True)
    return base


class TestExperimentManagerCreation:
    """Tests for creating new experiments."""

    def test_creates_unique_directory(self, tmp_base_dir: Path):
        """A new experiment should create a unique timestamped directory."""
        mgr = ExperimentManager(base_dir=tmp_base_dir, model_name="TestModel")
        assert mgr.experiment_dir.exists()
        assert mgr.experiment_dir.is_dir()
        assert mgr.experiment_id.startswith("run_")
        assert mgr.model_name == "TestModel"

    def test_two_experiments_get_different_dirs(self, tmp_base_dir: Path):
        """Two experiments for the same model should not share a directory."""
        import time
        mgr1 = ExperimentManager(base_dir=tmp_base_dir, model_name="TestModel")
        time.sleep(1.1)  # Ensure different timestamp
        mgr2 = ExperimentManager(base_dir=tmp_base_dir, model_name="TestModel")
        assert mgr1.experiment_dir != mgr2.experiment_dir
        assert mgr1.experiment_id != mgr2.experiment_id

    def test_model_dir_structure(self, tmp_base_dir: Path):
        """Experiment dir should be nested: base_dir / model_name / run_ID."""
        mgr = ExperimentManager(base_dir=tmp_base_dir, model_name="MobileNetV3")
        assert mgr.model_dir == tmp_base_dir / "MobileNetV3"
        assert mgr.experiment_dir.parent == mgr.model_dir


class TestExperimentManagerResume:
    """Tests for resuming existing experiments."""

    def test_resume_specific_id(self, tmp_base_dir: Path):
        """Resuming with an explicit ID should reuse the existing directory."""
        mgr1 = ExperimentManager(base_dir=tmp_base_dir, model_name="TestModel")
        run_id = mgr1.experiment_id

        mgr2 = ExperimentManager(
            base_dir=tmp_base_dir,
            model_name="TestModel",
            resume_experiment_id=run_id,
        )
        assert mgr2.experiment_dir == mgr1.experiment_dir
        assert mgr2.experiment_id == run_id

    def test_resume_latest(self, tmp_base_dir: Path):
        """Resuming with 'latest' should find the most recent run."""
        import time
        mgr1 = ExperimentManager(base_dir=tmp_base_dir, model_name="TestModel")
        time.sleep(1.1)
        mgr2 = ExperimentManager(base_dir=tmp_base_dir, model_name="TestModel")

        mgr_resume = ExperimentManager(
            base_dir=tmp_base_dir,
            model_name="TestModel",
            resume_experiment_id="latest",
        )
        assert mgr_resume.experiment_id == mgr2.experiment_id

    def test_resume_nonexistent_raises(self, tmp_base_dir: Path):
        """Resuming a non-existent experiment ID should raise FileNotFoundError."""
        with pytest.raises(FileNotFoundError):
            ExperimentManager(
                base_dir=tmp_base_dir,
                model_name="TestModel",
                resume_experiment_id="run_99990101_000000",
            )

    def test_resume_latest_no_runs_raises(self, tmp_base_dir: Path):
        """Resuming 'latest' with no prior runs should raise FileNotFoundError."""
        with pytest.raises(FileNotFoundError):
            ExperimentManager(
                base_dir=tmp_base_dir,
                model_name="NoRunsModel",
                resume_experiment_id="latest",
            )


class TestExperimentManagerArtifacts:
    """Tests for saving experiment artifacts."""

    def test_save_config_snapshot(self, tmp_base_dir: Path):
        """Config snapshot should be saved as YAML inside the experiment dir."""
        mgr = ExperimentManager(base_dir=tmp_base_dir, model_name="TestModel")
        config = {"training": {"epochs": 25, "lr": 0.001}}
        path = mgr.save_config_snapshot(config)
        assert path.exists()
        assert path.name == "training_config.yaml"

    def test_save_metrics(self, tmp_base_dir: Path):
        """Metrics should be saved as JSON inside the experiment dir."""
        mgr = ExperimentManager(base_dir=tmp_base_dir, model_name="TestModel")
        metrics = {"accuracy": 0.99, "loss": 0.05}
        path = mgr.save_metrics(metrics)
        assert path.exists()
        loaded = json.loads(path.read_text())
        assert loaded["accuracy"] == 0.99

    def test_save_history(self, tmp_base_dir: Path):
        """Training history should be saved as CSV inside the experiment dir."""
        mgr = ExperimentManager(base_dir=tmp_base_dir, model_name="TestModel")
        history = [
            {"epoch": 1, "train_loss": 0.5, "val_loss": 0.4},
            {"epoch": 2, "train_loss": 0.3, "val_loss": 0.2},
        ]
        path = mgr.save_history(history)
        assert path.exists()
        assert path.name == "history.csv"

    def test_save_empty_history(self, tmp_base_dir: Path):
        """Saving empty history should not crash."""
        mgr = ExperimentManager(base_dir=tmp_base_dir, model_name="TestModel")
        path = mgr.save_history([])
        # File should not be created for empty history
        assert not path.exists()

    def test_tensorboard_dir(self, tmp_base_dir: Path):
        """TensorBoard dir should be created inside the experiment directory."""
        mgr = ExperimentManager(base_dir=tmp_base_dir, model_name="TestModel")
        tb_dir = mgr.get_tensorboard_dir()
        assert tb_dir.exists()
        assert tb_dir.parent == mgr.experiment_dir
        assert tb_dir.name == "tensorboard"

    def test_log_file_path(self, tmp_base_dir: Path):
        """Log file path should point inside the experiment directory."""
        mgr = ExperimentManager(base_dir=tmp_base_dir, model_name="TestModel")
        log_path = mgr.get_log_file_path()
        assert log_path.parent == mgr.experiment_dir
        assert log_path.name == "training.log"


class TestExperimentManagerDiscovery:
    """Tests for listing and finding experiments."""

    def test_find_latest_run(self, tmp_base_dir: Path):
        """find_latest_run should return the most recent experiment ID."""
        import time
        ExperimentManager(base_dir=tmp_base_dir, model_name="TestModel")
        time.sleep(1.1)
        mgr2 = ExperimentManager(base_dir=tmp_base_dir, model_name="TestModel")

        latest = ExperimentManager.find_latest_run(tmp_base_dir, "TestModel")
        assert latest == mgr2.experiment_id

    def test_find_latest_run_no_runs(self, tmp_base_dir: Path):
        """find_latest_run should return None if no runs exist."""
        result = ExperimentManager.find_latest_run(tmp_base_dir, "NonExistentModel")
        assert result is None

    def test_list_experiments(self, tmp_base_dir: Path):
        """list_experiments should return sorted experiment IDs."""
        import time
        mgr1 = ExperimentManager(base_dir=tmp_base_dir, model_name="TestModel")
        time.sleep(1.1)
        mgr2 = ExperimentManager(base_dir=tmp_base_dir, model_name="TestModel")

        experiments = ExperimentManager.list_experiments(tmp_base_dir, "TestModel")
        assert len(experiments) == 2
        assert experiments[0] == mgr1.experiment_id
        assert experiments[1] == mgr2.experiment_id

    def test_list_experiments_empty(self, tmp_base_dir: Path):
        """list_experiments should return empty list if no runs exist."""
        result = ExperimentManager.list_experiments(tmp_base_dir, "NoModel")
        assert result == []


class TestCheckpointManagerIntegration:
    """Tests for checkpoint manager integration."""

    def test_get_checkpoint_manager(self, tmp_base_dir: Path):
        """Checkpoint manager should be scoped to the experiment directory."""
        mgr = ExperimentManager(base_dir=tmp_base_dir, model_name="TestModel")
        ckpt_mgr = mgr.get_checkpoint_manager()
        assert ckpt_mgr.save_dir == mgr.experiment_dir
