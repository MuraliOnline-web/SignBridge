"""
run_resnet50_preflight.py

Pre-flight validation for Phase 3.4 ResNet50 baseline training.
Ensures the environment, model, configs, and ExperimentManager are ready
before committing to a multi-hour training run.
"""

import sys
import shutil
import logging
from pathlib import Path
import argparse

import torch

# Project imports
try:
    from signbridge.constants import CONFIG_DIR
    from signbridge.data import DataLoaderWrapper, StaticSignDataset, load_dataset_by_name
    from signbridge.models.static.resnet50 import ResNet50FeatureExtractor
    from signbridge.training.losses import LossFactory
    from signbridge.training.optimizer import OptimizerFactory
    from signbridge.training.scheduler import SchedulerFactory
    from signbridge.utils.config_utils import load_yaml_config
    from signbridge.training.experiment_manager import ExperimentManager
except ImportError as exc:
    print(f"[FAIL] Import error: {exc}")
    sys.exit(1)

def main():
    parser = argparse.ArgumentParser(description="Pre-flight validation for ResNet50 static training pipeline.")
    parser.add_argument(
        "--dataset",
        type=str,
        default="asl",
        choices=["asl", "isl_alphabet"],
        help="Dataset to validate ('asl' or 'isl_alphabet'). Default is 'asl'."
    )
    args = parser.parse_args()

    print("=" * 60)
    print(f"PRE-FLIGHT VALIDATION (ResNet50) - Dataset: {args.dataset}")
    print("=" * 60)

    try:
        # 1. Load config
        config = load_yaml_config(CONFIG_DIR / "training.yaml")
        device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        
        # 2. Verify Model Initialization
        model = ResNet50FeatureExtractor(
            num_classes=config["model"]["num_classes"],
            pretrained=config["model"]["pretrained"]
        ).to(device)
        print("[PASS] ResNet50 initializes successfully.")
        
        # 3. Verify ExperimentManager
        experiment = ExperimentManager(
            base_dir=Path(config["checkpointing"]["base_dir"]),
            model_name=config["model"]["name"],
            resume_experiment_id=None
        )
        print(f"[PASS] The new ExperimentManager creates a fresh experiment directory: {experiment.experiment_dir}")
        
        # 4. Verify DataLoader
        img_size = config["image"]["image_size"]
        ds = load_dataset_by_name(args.dataset, image_size=(img_size, img_size), training=True)

        # Validate dataset-model class-count alignment
        num_classes = config["model"]["num_classes"]
        if len(ds.classes) != num_classes:
            raise ValueError(
                f"Dataset-Model Class Mismatch: The selected dataset '{args.dataset}' "
                f"has {len(ds.classes)} classes, but the model configuration expects "
                f"{num_classes} classes. Please check configs/training.yaml."
            )

        train_loader, _, _ = DataLoaderWrapper.get_loaders(
            ds, batch_size=config["dataloader"]["batch_size"], num_workers=0
        )
        batch_x, batch_y = next(iter(train_loader))
        batch_x, batch_y = batch_x.to(device), batch_y.to(device)
        print(f"[PASS] The DataLoader loads one training batch correctly (shape: {batch_x.shape}).")
        
        # 5. Verify Forward Pass
        model.train()
        logits = model(batch_x)
        expected_shape = (batch_x.size(0), config["model"]["num_classes"])
        assert logits.shape == expected_shape, f"Shape mismatch: {logits.shape} != {expected_shape}"
        print(f"[PASS] A single forward pass produces an output of shape {expected_shape}.")
        
        # 6. Verify Loss Computation
        loss_fn = LossFactory.get_loss(name="crossentropy", training_cfg=config["training"])
        loss = loss_fn(logits, batch_y)
        loss.backward()
        print("[PASS] One loss computation completes successfully.")
        
        # 7. Verify Optimizer and Scheduler
        optimizer = OptimizerFactory.get_optimizer(model.parameters(), config["training"])
        scheduler = SchedulerFactory.get_scheduler(optimizer, config["scheduler"])
        print("[PASS] The optimizer and scheduler initialize correctly.")
        
        # 8. Verify Checkpoint Directory is Writable
        ckpt_mgr = experiment.get_checkpoint_manager()
        assert ckpt_mgr.save_dir.exists() and os.access(ckpt_mgr.save_dir, os.W_OK)
        print("[PASS] The checkpoint directory is writable.")
        
        # 9. Clean up pre-flight directory so the real run creates a fresh one
        shutil.rmtree(experiment.experiment_dir)
        print("[PASS] Cleaned up pre-flight directory.")
        
        print("\n[OK] Pre-flight validation passed.")
        
    except Exception as e:
        print(f"\n[FAIL] Pre-flight validation failed: {e}")
        import traceback
        traceback.print_exc()
        sys.exit(1)

if __name__ == "__main__":
    import os
    main()
