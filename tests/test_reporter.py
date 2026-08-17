"""Unit tests for TrainingReporter and ExperimentRegistry schema safety."""

import csv
import tempfile
from pathlib import Path

import pandas as pd
import pytest

from signbridge.evaluation.reporter import (
    ExperimentRegistry,
    SchemaValidationError,
    TrainingReporter,
    _migrate_csv_schema,
    _validate_csv,
)


@pytest.fixture
def temp_output_dir(tmp_path: Path) -> Path:
    out_dir = tmp_path / "reports"
    out_dir.mkdir(parents=True, exist_ok=True)
    return out_dir


class TestReporterSchemaMigration:
    """Tests for CSV schema migration and row validation."""

    def test_migrate_32_to_34_columns(self, temp_output_dir: Path):
        csv_path = temp_output_dir / "training_summary.csv"

        header_32 = [
            "Model", "Dataset", "Task", "Number of Classes", "Epochs Configured",
            "Epochs Completed", "Best Epoch", "Best Validation Accuracy",
            "Best Validation Loss", "Test Accuracy", "Precision", "Recall",
            "F1 Score", "Training Loss", "Test Loss", "Total Parameters",
            "Trainable Parameters", "Model Size (MB)", "Optimizer", "Scheduler",
            "Learning Rate", "Batch Size", "Image Size", "Training Device",
            "Training Time", "Average Epoch Time", "Checkpoint Path",
            "TensorBoard Log Path", "Training Report Path", "Training Date",
            "Git Commit SHA", "Training Status"
        ]
        row_32 = ["ModelA", "ASL", "Task1", "29", "10", "10", "5", "99%", "0.1", "99%", "99%", "99%", "99%", "0.1", "0.1", "1000", "1000", "5.0", "Adam", "Step", "0.01", "32", "224x224", "CPU", "1.0h", "10s", "ckpt.pth", "tb", "rpt.md", "2026-01-01", "sha", "Completed"]

        with open(csv_path, "w", newline="", encoding="utf-8") as f:
            w = csv.writer(f)
            w.writerow(header_32)
            w.writerow(row_32)

        reporter = TrainingReporter(output_dir=temp_output_dir)
        _migrate_csv_schema(csv_path, reporter.columns)

        df = pd.read_csv(csv_path, keep_default_na=False)
        assert len(df.columns) == 34
        assert "Experiment ID" in df.columns
        assert "Experiment Directory" in df.columns
        assert df.iloc[0]["Experiment ID"] == "N/A"
        assert df.iloc[0]["Model"] == "ModelA"

    def test_validate_csv_raises_on_mismatch(self, temp_output_dir: Path):
        csv_path = temp_output_dir / "bad.csv"
        with open(csv_path, "w", newline="", encoding="utf-8") as f:
            f.write("A,B,C\n1,2\n")

        with pytest.raises(SchemaValidationError):
            _validate_csv(csv_path, 3)

    def test_reporter_update_markdown(self, temp_output_dir: Path):
        reporter = TrainingReporter(output_dir=temp_output_dir)
        reporter.append_record({
            "Model": "TestNet",
            "Dataset": "ASL",
            "Experiment ID": "run_test_001",
            "Experiment Directory": str(temp_output_dir),
        })

        assert reporter.csv_path.exists()
        assert reporter.md_path.exists()

        df = pd.read_csv(reporter.csv_path)
        assert len(df.columns) == 34
        assert df.iloc[0]["Model"] == "TestNet"
        assert df.iloc[0]["Experiment ID"] == "run_test_001"
