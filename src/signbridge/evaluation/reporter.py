"""Training reporting and experiment registry infrastructure.

Provides :class:`TrainingReporter` for CSV + Markdown training summaries and
:class:`ExperimentRegistry` for centralized lifecycle tracking.

Both classes are resilient to schema evolution: if the canonical column list
grows, existing CSV files are migrated transparently (missing columns are
backfilled with ``N/A``) rather than silently corrupted.
"""

import csv
import json
import logging
from pathlib import Path
from typing import Any, Dict, List

import pandas as pd

logger = logging.getLogger(__name__)


class SchemaValidationError(Exception):
    """Raised when a CSV file contains rows that do not match the expected schema."""


def dataframe_to_markdown(df: pd.DataFrame) -> str:
    """Format a pandas DataFrame as a GitHub Flavored Markdown table."""
    try:
        return df.to_markdown(index=False)
    except ImportError:
        cols = [str(c) for c in df.columns]
        header = "| " + " | ".join(cols) + " |\n"
        separator = "| " + " | ".join(["---"] * len(cols)) + " |\n"
        rows = []
        for _, row in df.iterrows():
            row_str = "| " + " | ".join([str(val) for val in row.values]) + " |"
            rows.append(row_str)
        return header + separator + "\n".join(rows)


def _migrate_csv_schema(
    csv_path: Path,
    canonical_columns: List[str],
    *,
    backfill_value: str = "N/A",
) -> None:
    """Migrate an existing CSV file to match the *canonical_columns* schema.

    The migration handles two cases transparently:

    1. **Missing columns** – columns present in *canonical_columns* but absent
       from the CSV header are added, and existing rows are backfilled with
       *backfill_value*.
    2. **Extra-field rows** – rows that contain more fields than the header
       (e.g. because new columns were appended without updating the header)
       are re-mapped positionally to the canonical schema.

    All existing data is preserved; no rows are dropped or silently skipped.

    Parameters
    ----------
    csv_path:
        Absolute path to the CSV file to migrate.
    canonical_columns:
        The authoritative, up-to-date list of column names.
    backfill_value:
        Value used to fill newly-added columns for historical rows.
    """
    if not csv_path.exists():
        return

    # Read raw rows -------------------------------------------------------
    raw_rows: List[List[str]] = []
    with open(csv_path, "r", newline="", encoding="utf-8") as fh:
        reader = csv.reader(fh)
        for row in reader:
            raw_rows.append(row)

    if not raw_rows:
        return  # empty file, nothing to migrate

    existing_header = raw_rows[0]
    data_rows = [r for r in raw_rows[1:] if any(cell.strip() for cell in r)]

    # Determine missing columns -------------------------------------------
    missing_cols = [c for c in canonical_columns if c not in existing_header]

    if not missing_cols and len(existing_header) == len(canonical_columns):
        # Schema already up-to-date; still check for over-wide rows.
        needs_rewrite = any(len(r) != len(canonical_columns) for r in data_rows)
        if not needs_rewrite:
            return  # nothing to do

    logger.info(
        "Migrating CSV schema: %s → %s columns (adding %s)",
        len(existing_header),
        len(canonical_columns),
        missing_cols or "none (fixing row widths)",
    )

    # Rebuild every row against the canonical schema ----------------------
    migrated_rows: List[List[str]] = []
    for row in data_rows:
        row_dict: Dict[str, str] = {}

        # Map fields covered by the old header
        for j, col in enumerate(existing_header):
            if j < len(row):
                row_dict[col] = row[j]

        # If the row has extra fields beyond the old header, map them to
        # the missing columns positionally (this is exactly the situation
        # that caused the original crash).
        if len(row) > len(existing_header):
            extra_fields = row[len(existing_header):]
            for k, col in enumerate(missing_cols):
                if k < len(extra_fields):
                    row_dict[col] = extra_fields[k]

        # Build canonical row, backfilling where needed
        canonical_row = [row_dict.get(col, backfill_value) for col in canonical_columns]
        migrated_rows.append(canonical_row)

    # Write the migrated CSV ----------------------------------------------
    with open(csv_path, "w", newline="", encoding="utf-8") as fh:
        writer = csv.writer(fh)
        writer.writerow(canonical_columns)
        writer.writerows(migrated_rows)

    logger.info(
        "CSV migration complete: %d data rows, %d columns each.",
        len(migrated_rows),
        len(canonical_columns),
    )


def _validate_csv(csv_path: Path, expected_columns: int) -> None:
    """Validate that every row in a CSV has exactly *expected_columns* fields.

    Raises
    ------
    SchemaValidationError
        If any row has a field count that differs from *expected_columns*.
        The error message identifies the offending line(s).
    """
    if not csv_path.exists():
        return

    violations: List[str] = []
    with open(csv_path, "r", newline="", encoding="utf-8") as fh:
        reader = csv.reader(fh)
        for line_no, row in enumerate(reader, start=1):
            if line_no == 1:
                # Validate header
                if len(row) != expected_columns:
                    violations.append(
                        f"Line {line_no} (header): expected {expected_columns} "
                        f"columns, found {len(row)}"
                    )
                continue
            # Skip blank trailing lines
            if not any(cell.strip() for cell in row):
                continue
            if len(row) != expected_columns:
                violations.append(
                    f"Line {line_no}: expected {expected_columns} fields, "
                    f"found {len(row)}"
                )

    if violations:
        detail = "; ".join(violations)
        raise SchemaValidationError(
            f"CSV validation failed for {csv_path.name}: {detail}"
        )


# =========================================================================
# ExperimentRegistry
# =========================================================================


class ExperimentRegistry:
    """Centralized Experiment Registry for tracking model training lifecycle across all phases.

    Appends structured records to ``outputs/reports/experiment_registry.csv`` and
    ``outputs/reports/experiment_registry.md``. Never overwrites existing records.

    The registry is resilient to schema evolution: if ``REGISTRY_COLUMNS`` is
    extended, any pre-existing CSV is automatically migrated before new records
    are appended.
    """

    REGISTRY_COLUMNS: List[str] = [
        "Experiment ID",
        "Run ID",
        "Timestamp",
        "Model Name",
        "Dataset Name",
        "Number of Classes",
        "Epochs Requested",
        "Epochs Completed",
        "Best Epoch",
        "Training Time",
        "Best Validation Accuracy",
        "Best Validation Loss",
        "Test Accuracy",
        "Precision",
        "Recall",
        "F1 Score",
        "Learning Rate",
        "Optimizer",
        "Scheduler",
        "Batch Size",
        "Image Size",
        "Total Parameters",
        "Trainable Parameters",
        "Early Stopping Triggered",
        "Final Status",
        "Checkpoint Directory",
        "Best Model Path",
        "Last Model Path",
        "TensorBoard Directory",
        "Report Directory",
    ]

    def __init__(self, output_dir: str | Path = "outputs/reports") -> None:
        self.output_dir = Path(output_dir)
        self.output_dir.mkdir(parents=True, exist_ok=True)
        self.csv_path = self.output_dir / "experiment_registry.csv"
        self.md_path = self.output_dir / "experiment_registry.md"

    def log_experiment(self, record: Dict[str, Any]) -> None:
        """Append a new experiment record to the CSV registry and update Markdown."""
        # Migrate schema if needed before appending
        _migrate_csv_schema(self.csv_path, self.REGISTRY_COLUMNS)

        file_exists = self.csv_path.exists() and self.csv_path.stat().st_size > 0
        row = {col: record.get(col, "N/A") for col in self.REGISTRY_COLUMNS}

        with open(self.csv_path, mode="a", newline="", encoding="utf-8") as f:
            writer = csv.DictWriter(f, fieldnames=self.REGISTRY_COLUMNS)
            if not file_exists:
                writer.writeheader()
            writer.writerow(row)

        # Validate before generating markdown
        _validate_csv(self.csv_path, len(self.REGISTRY_COLUMNS))
        self._update_markdown_registry()

    def _update_markdown_registry(self) -> None:
        if not self.csv_path.exists():
            return

        _migrate_csv_schema(self.csv_path, self.REGISTRY_COLUMNS)
        _validate_csv(self.csv_path, len(self.REGISTRY_COLUMNS))

        df = pd.read_csv(self.csv_path, keep_default_na=False)

        md_content = "# 📊 SignBridge Central Experiment Registry\n\n"
        md_content += (
            "Complete historical tracking of all model training experiments "
            "across all project phases.\n\n"
        )

        # -----------------------------------------------------------------
        # Model Comparison Table
        # -----------------------------------------------------------------
        md_content += "## 🏆 Model Comparison Summary\n\n"
        comparison_cols = [
            "Model Name",
            "Dataset Name",
            "Test Accuracy",
            "F1 Score",
            "Best Epoch",
            "Training Time",
            "Final Status",
        ]
        available_cols = [c for c in comparison_cols if c in df.columns]
        if available_cols:
            comp_df = df[available_cols].drop_duplicates(subset=["Model Name"], keep="last")
            md_content += dataframe_to_markdown(comp_df) + "\n\n"

        # -----------------------------------------------------------------
        # Full Historical Registry
        # -----------------------------------------------------------------
        md_content += "## 📜 Full Historical Experiment Log\n\n"
        md_content += dataframe_to_markdown(df) + "\n"

        with open(self.md_path, mode="w", encoding="utf-8") as f:
            f.write(md_content)


# =========================================================================
# TrainingReporter
# =========================================================================


class TrainingReporter:
    """Generates automated generic training summaries appended to CSV and rendered as Markdown.

    Also forwards records to the central ExperimentRegistry for complete lifecycle tracking.

    The reporter is resilient to schema evolution: if ``columns`` is extended,
    any pre-existing CSV is automatically migrated before new records are
    appended.  Before generating the Markdown summary, the CSV is validated
    to ensure every row matches the expected schema.  Corrupted files raise
    :class:`SchemaValidationError` rather than being silently truncated.
    """

    def __init__(self, output_dir: str | Path = "outputs/reports"):
        self.output_dir = Path(output_dir)
        self.output_dir.mkdir(parents=True, exist_ok=True)
        self.csv_path = self.output_dir / "training_summary.csv"
        self.md_path = self.output_dir / "training_summary.md"
        self.registry = ExperimentRegistry(output_dir=self.output_dir)

        self.columns = [
            "Model",
            "Dataset",
            "Task",
            "Number of Classes",
            "Epochs Configured",
            "Epochs Completed",
            "Best Epoch",
            "Best Validation Accuracy",
            "Best Validation Loss",
            "Test Accuracy",
            "Precision",
            "Recall",
            "F1 Score",
            "Training Loss",
            "Test Loss",
            "Total Parameters",
            "Trainable Parameters",
            "Model Size (MB)",
            "Optimizer",
            "Scheduler",
            "Learning Rate",
            "Batch Size",
            "Image Size",
            "Training Device",
            "Training Time",
            "Average Epoch Time",
            "Checkpoint Path",
            "TensorBoard Log Path",
            "Training Report Path",
            "Training Date",
            "Git Commit SHA",
            "Training Status",
            "Experiment ID",
            "Experiment Directory",
        ]

    def append_record(self, record: Dict[str, Any]):
        """Append a training record to the CSV summary.

        If the existing CSV has a stale header (fewer columns than the
        canonical schema), the file is transparently migrated first so
        that old rows are padded with ``N/A`` and the header is updated.
        """
        # Step 1 – migrate schema if the CSV already exists with an old header
        _migrate_csv_schema(self.csv_path, self.columns)

        file_exists = self.csv_path.exists() and self.csv_path.stat().st_size > 0
        row = {col: record.get(col, "N/A") for col in self.columns}

        with open(self.csv_path, mode="a", newline="", encoding="utf-8") as f:
            writer = csv.DictWriter(f, fieldnames=self.columns)
            if not file_exists:
                writer.writeheader()
            writer.writerow(row)

        # Step 2 – validate before generating markdown
        _validate_csv(self.csv_path, len(self.columns))

        # Step 3 – regenerate markdown
        self._update_markdown()

        # Step 4 – forward to ExperimentRegistry
        exp_id = record.get("Experiment ID", "N/A")
        exp_dir = Path(record.get("Experiment Directory", "."))
        model_name = record.get("Model", "N/A")

        registry_record = {
            "Experiment ID": exp_id,
            "Run ID": exp_id,
            "Timestamp": record.get("Training Date", "N/A"),
            "Model Name": model_name,
            "Dataset Name": record.get("Dataset", "N/A"),
            "Number of Classes": record.get("Number of Classes", "N/A"),
            "Epochs Requested": record.get("Epochs Configured", "N/A"),
            "Epochs Completed": record.get("Epochs Completed", "N/A"),
            "Best Epoch": record.get("Best Epoch", "N/A"),
            "Training Time": record.get("Training Time", "N/A"),
            "Best Validation Accuracy": record.get("Best Validation Accuracy", "N/A"),
            "Best Validation Loss": record.get("Best Validation Loss", "N/A"),
            "Test Accuracy": record.get("Test Accuracy", "N/A"),
            "Precision": record.get("Precision", "N/A"),
            "Recall": record.get("Recall", "N/A"),
            "F1 Score": record.get("F1 Score", "N/A"),
            "Learning Rate": record.get("Learning Rate", "N/A"),
            "Optimizer": record.get("Optimizer", "N/A"),
            "Scheduler": record.get("Scheduler", "N/A"),
            "Batch Size": record.get("Batch Size", "N/A"),
            "Image Size": record.get("Image Size", "N/A"),
            "Total Parameters": record.get("Total Parameters", "N/A"),
            "Trainable Parameters": record.get("Trainable Parameters", "N/A"),
            "Early Stopping Triggered": "Yes"
            if record.get("Training Status") == "Early Stopped"
            else "No",
            "Final Status": record.get("Training Status", "Completed"),
            "Checkpoint Directory": str(exp_dir),
            "Best Model Path": str(exp_dir / "best_model.pth"),
            "Last Model Path": str(exp_dir / "last_model.pth"),
            "TensorBoard Directory": record.get("TensorBoard Log Path", str(exp_dir / "tensorboard")),
            "Report Directory": str(exp_dir),
        }
        self.registry.log_experiment(registry_record)

    def _update_markdown(self):
        """Regenerate the Markdown training summary from the CSV."""
        if not self.csv_path.exists():
            return

        _migrate_csv_schema(self.csv_path, self.columns)
        _validate_csv(self.csv_path, len(self.columns))

        df = pd.read_csv(self.csv_path, keep_default_na=False)
        md_content = "# Automated Training Summary\n\n"
        md_content += dataframe_to_markdown(df) + "\n"

        with open(self.md_path, mode="w", encoding="utf-8") as f:
            f.write(md_content)

