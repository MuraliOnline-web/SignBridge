"""
validate_checkpoint_safety.py

Lightweight verification script to test ExperimentManager's checkpoint safety system.
Ensures cross-architecture checkpoint loading is strictly blocked.
"""

import sys
import logging
import shutil
import tempfile
import torch
from pathlib import Path

from signbridge.training.experiment_manager import ExperimentManager

logging.basicConfig(level=logging.INFO, format="%(levelname)s | %(message)s")
logger = logging.getLogger("validate_checkpoint_safety")

def test_checkpoint_safety():
    print("=" * 60)
    print("CHECKPOINT SAFETY SYSTEM VALIDATION")
    print("=" * 60)

    test_cases = [
        ("resnet50", "mobilenetv3_small", "ResNet50 cannot load MobileNet checkpoints"),
        ("resnet50", "efficientnet_b0", "ResNet50 cannot load EfficientNet checkpoints"),
        ("mobilenetv3_small", "resnet50", "MobileNet cannot load ResNet checkpoints"),
        ("efficientnet_b0", "resnet50", "EfficientNet cannot load ResNet checkpoints"),
    ]

    all_passed = True
    temp_dir = Path(tempfile.mkdtemp())

    try:
        for target_model, ckpt_model, description in test_cases:
            exp_manager = ExperimentManager(
                base_dir=temp_dir,
                model_name=target_model,
                resume_experiment_id=None
            )

            mock_checkpoint = {
                "epoch": 5,
                "model_name": ckpt_model,
                "dataset_name": "ASL Alphabet",
                "val_acc": 0.95
            }

            try:
                exp_manager.validate_checkpoint_safety(mock_checkpoint)
                print(f"❌ FAIL: {description} — Mismatch was NOT blocked!")
                all_passed = False
            except ValueError as err:
                print(f"✓ PASS: {description}")
                print(f"   Blocked with error: {err}")

        print("\nTesting against real existing checkpoints on disk...")

        real_checkpoints = [
            ("saved_models/mobilenetv3_asl/best_model.pth", "resnet50", "Real MobileNet -> ResNet50 target"),
            ("saved_models/static/EfficientNetB0/best_model.pth", "resnet50", "Real EfficientNet -> ResNet50 target")
        ]

        for ckpt_path_str, target_model, description in real_checkpoints:
            ckpt_path = Path(ckpt_path_str)
            if not ckpt_path.exists():
                print(f"⚠️ Skipping {ckpt_path_str} (file not found)")
                continue

            checkpoint = torch.load(ckpt_path, map_location="cpu")
            exp_manager = ExperimentManager(
                base_dir=temp_dir,
                model_name=target_model,
                resume_experiment_id=None
            )

            try:
                exp_manager.validate_checkpoint_safety(checkpoint)
                print(f"❌ FAIL: {description} — Mismatch was NOT blocked!")
                all_passed = False
            except ValueError as err:
                print(f"✓ PASS: {description}")
                print(f"   Blocked with error: {err}")

    finally:
        shutil.rmtree(temp_dir, ignore_errors=True)

    print("=" * 60)
    if all_passed:
        print("✅ ALL CHECKPOINT SAFETY TESTS PASSED.")
    else:
        print("❌ SOME CHECKPOINT SAFETY TESTS FAILED.")
        sys.exit(1)

if __name__ == "__main__":
    test_checkpoint_safety()
