"""
validate_model_agnostic_framework.py

Lightweight validation script to verify that the SignBridge framework is completely
model-agnostic, single-source-of-truth driven, experiment-isolated, and production-ready.

DOES NOT:
    - Retrain any models
    - Execute training epochs
    - Overwrite or evaluate real checkpoints
    - Mutate existing experiment directories
"""

import sys
import shutil
import tempfile
from pathlib import Path

import torch

try:
    from signbridge.constants import CONFIG_DIR
    from signbridge.models import ModelFactory
    from signbridge.training.experiment_manager import ExperimentManager
    from signbridge.evaluation.reporter import ExperimentRegistry
    from signbridge.utils.config_utils import load_yaml_config
except ImportError as exc:
    print(f"❌ Import error: {exc}")
    sys.exit(1)


def test_model_factory():
    print("\n1. Validating ModelFactory...")
    supported = ModelFactory.list_supported_models()
    print(f"   Supported models: {supported}")

    test_cases = ["mobilenetv3_small", "efficientnet_b0", "resnet50"]
    for model_name in test_cases:
        model = ModelFactory.get_model(model_name, num_classes=29, pretrained=False)
        param_count = sum(p.numel() for p in model.parameters())
        print(f"   ✓ Successfully instantiated '{model_name}': {type(model).__name__} ({param_count:,} params)")


def test_experiment_manager_dynamic_paths():
    print("\n2. Validating ExperimentManager Dynamic Paths & Single Source of Truth...")
    with tempfile.TemporaryDirectory() as tmp_dir:
        base_path = Path(tmp_dir)
        
        models_to_test = ["mobilenetv3_small", "efficientnet_b0", "resnet50"]
        for m_name in models_to_test:
            exp = ExperimentManager(base_dir=base_path, model_name=m_name)
            
            exp_name = exp.get_experiment_name("ASL Alphabet")
            assert m_name.lower().replace("-", "_") in exp_name, f"Experiment name missing model name: {exp_name}"
            assert exp.experiment_dir.exists(), f"Experiment directory not created: {exp.experiment_dir}"
            assert exp.figures_dir.name == "figures", "Figures dir mismatch"
            assert exp.get_tensorboard_dir().name == "tensorboard", "TensorBoard dir mismatch"
            
            print(f"   ✓ '{m_name}' -> Run Dir: {exp.experiment_dir.name} | Exp Name: {exp_name}")


def test_checkpoint_resume_safety():
    print("\n3. Validating Checkpoint Resume Safety...")
    with tempfile.TemporaryDirectory() as tmp_dir:
        exp = ExperimentManager(base_dir=Path(tmp_dir), model_name="resnet50")
        
        valid_state = {"epoch": 1, "model_name": "resnet50", "dataset_name": "ASL Alphabet"}
        invalid_state = {"epoch": 1, "model_name": "mobilenetv3_small", "dataset_name": "ASL Alphabet"}
        
        assert exp.validate_checkpoint_safety(valid_state), "Valid checkpoint rejected"
        
        try:
            exp.validate_checkpoint_safety(invalid_state)
            print("   ❌ Resume safety check failed to catch model mismatch!")
            sys.exit(1)
        except ValueError as exc:
            print(f"   ✓ Successfully caught model mismatch: {exc}")


def test_experiment_registry():
    print("\n4. Validating Centralized Experiment Registry (CSV & MD)...")
    with tempfile.TemporaryDirectory() as tmp_dir:
        registry = ExperimentRegistry(output_dir=Path(tmp_dir))
        
        dummy_record = {
            "Experiment ID": "run_20260804_test",
            "Run ID": "run_20260804_test",
            "Timestamp": "2026-08-04 21:00:00",
            "Model Name": "ResNet50",
            "Dataset Name": "ASL Alphabet",
            "Number of Classes": 29,
            "Epochs Requested": 35,
            "Epochs Completed": 35,
            "Best Epoch": 28,
            "Training Time": "1.25h",
            "Best Validation Accuracy": "99.95%",
            "Best Validation Loss": "0.0025",
            "Test Accuracy": "99.94%",
            "Precision": "99.93%",
            "Recall": "99.94%",
            "F1 Score": "99.93%",
            "Learning Rate": 0.0001,
            "Optimizer": "AdamW",
            "Scheduler": "ReduceLROnPlateau",
            "Batch Size": 32,
            "Image Size": "224x224",
            "Total Parameters": "23,564,861",
            "Trainable Parameters": "23,564,861",
            "Early Stopping Triggered": "No",
            "Final Status": "Completed",
            "Checkpoint Directory": str(Path(tmp_dir) / "ResNet50" / "run_20260804_test"),
            "Best Model Path": str(Path(tmp_dir) / "ResNet50" / "run_20260804_test" / "best_model.pth"),
            "Last Model Path": str(Path(tmp_dir) / "ResNet50" / "run_20260804_test" / "last_model.pth"),
            "TensorBoard Directory": str(Path(tmp_dir) / "ResNet50" / "run_20260804_test" / "tensorboard"),
            "Report Directory": str(Path(tmp_dir) / "ResNet50" / "run_20260804_test"),
        }
        
        registry.log_experiment(dummy_record)
        
        assert registry.csv_path.exists(), "CSV registry not created"
        assert registry.md_path.exists(), "Markdown registry not created"
        
        md_text = registry.md_path.read_text(encoding="utf-8")
        assert "# 📊 SignBridge Central Experiment Registry" in md_text
        assert "ResNet50" in md_text
        print("   ✓ ExperimentRegistry successfully created CSV and Markdown tables.")


def main():
    print("=" * 70)
    print("MODEL-AGNOSTIC FRAMEWORK LIGHTWEIGHT VALIDATION")
    print("=" * 70)
    
    test_model_factory()
    test_experiment_manager_dynamic_paths()
    test_checkpoint_resume_safety()
    test_experiment_registry()
    
    print("\n" + "=" * 70)
    print("✅ ALL LIGHTWEIGHT VALIDATION CHECKS PASSED SUCCESSFULLY!")
    print("   SignBridge is completely model-agnostic and production-ready.")
    print("=" * 70 + "\n")


if __name__ == "__main__":
    main()
