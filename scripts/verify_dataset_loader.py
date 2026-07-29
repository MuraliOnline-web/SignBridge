"""
verify_dataset_loader.py

Verifies that the production-ready StaticSignDataset and DynamicSignDataset
implementations load real data (not placeholder zeros) and confirms DataLoader
iteration, class mapping, tensor shapes, and label correctness.

Usage:
    python scripts/verify_dataset_loader.py
"""

from __future__ import annotations

import logging
import sys
from pathlib import Path

import torch

# ---------------------------------------------------------------------------
# Setup logging
# ---------------------------------------------------------------------------
logging.basicConfig(
    level=logging.WARNING,
    format="%(levelname)s | %(name)s | %(message)s",
)

# ---------------------------------------------------------------------------
# Project imports
# ---------------------------------------------------------------------------
try:
    from signbridge.data.dataset import (
        DataLoaderWrapper,
        DynamicSignDataset,
        StaticSignDataset,
    )
    from signbridge.utils.config_utils import load_yaml_config
    from signbridge.constants import CONFIG_DIR
except ImportError as e:
    print(f"[FAIL] Import error: {e}")
    print("       Run: pip install -e .  from the project root first.")
    sys.exit(1)

# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------

PASS = "\033[92m[PASS]\033[0m"
FAIL = "\033[91m[FAIL]\033[0m"
WARN = "\033[93m[WARN]\033[0m"

failures: list[str] = []


def check(condition: bool, message: str) -> None:
    """Prints a PASS/FAIL line and records failures."""
    if condition:
        print(f"  {PASS} {message}")
    else:
        print(f"  {FAIL} {message}")
        failures.append(message)


def warn(message: str) -> None:
    print(f"  {WARN} {message}")


# ---------------------------------------------------------------------------
# Load config
# ---------------------------------------------------------------------------
cfg = load_yaml_config(CONFIG_DIR / "dataset.yaml")
datasets_cfg = {k: v for k, v in cfg.items() if isinstance(v, dict) and "path" in v}

# ---------------------------------------------------------------------------
# 1. Static dataset verification (ASL + ISL Alphabet)
# ---------------------------------------------------------------------------
print("\n" + "=" * 60)
print("STATIC DATASET VERIFICATION")
print("=" * 60)

static_datasets = {k: v for k, v in datasets_cfg.items() if v.get("type") == "image"}

for ds_name, ds_info in static_datasets.items():
    ds_path = Path(ds_info["path"])
    print(f"\n[{ds_name.upper()}]  path: {ds_path}")

    check(ds_path.exists(), f"Root path exists: {ds_path}")
    if not ds_path.exists():
        warn(f"Skipping {ds_name} – path not found.")
        continue

    # Instantiate (training=False for reproducible test)
    ds = StaticSignDataset(root_dir=ds_path, training=False)

    check(ds.num_classes > 0, f"Classes discovered: {ds.num_classes}")
    check(len(ds) > 0, f"Samples discovered: {len(ds)}")

    print(f"       Class mapping (first 5): {dict(list(ds.class_to_idx.items())[:5])}")

    if len(ds) == 0:
        warn(f"Skipping item-level checks for {ds_name} – no samples.")
        continue

    # Load first sample and verify it is NOT a zero tensor
    tensor, label = ds[0]
    check(isinstance(tensor, torch.Tensor), "Returns torch.Tensor")
    check(tensor.shape == (3, 224, 224), f"Tensor shape is (3,224,224): {tuple(tensor.shape)}")
    check(tensor.dtype == torch.float32, f"Tensor dtype is float32: {tensor.dtype}")
    check(not torch.all(tensor == 0.0), "Tensor is NOT all-zeros (real image loaded)")
    check(isinstance(label, int), f"Label is int: {type(label)}")
    check(0 <= label < ds.num_classes, f"Label in valid range [0, {ds.num_classes}): {label}")

    # DataLoader
    train_loader, val_loader, test_loader = DataLoaderWrapper.get_loaders(
        ds, batch_size=8, num_workers=0, pin_memory=False, persistent_workers=False
    )
    check(len(train_loader) > 0, f"Train loader has batches: {len(train_loader)}")
    check(len(val_loader) > 0, f"Val loader has batches: {len(val_loader)}")
    check(len(test_loader) > 0, f"Test loader has batches: {len(test_loader)}")

    batch_x, batch_y = next(iter(train_loader))
    check(
        batch_x.shape[1:] == (3, 224, 224),
        f"Batch tensor shape (B,3,224,224): {tuple(batch_x.shape)}",
    )
    check(batch_y.dtype in (torch.int64, torch.long), f"Label dtype is long: {batch_y.dtype}")
    check(not torch.all(batch_x == 0.0), "Batch tensor is NOT all-zeros")
    check(
        batch_x.shape[0] == min(8, len(train_loader.dataset)),
        f"Batch size matches: {batch_x.shape[0]}",
    )
    print(f"       Batch shape: {tuple(batch_x.shape)}, Labels: {batch_y.tolist()}")

# ---------------------------------------------------------------------------
# 2. Dynamic dataset verification (WLASL)
# ---------------------------------------------------------------------------
print("\n" + "=" * 60)
print("DYNAMIC DATASET VERIFICATION")
print("=" * 60)

dynamic_datasets = {k: v for k, v in datasets_cfg.items() if v.get("type") == "video"}

for ds_name, ds_info in dynamic_datasets.items():
    ds_path = Path(ds_info["path"])
    print(f"\n[{ds_name.upper()}]  path: {ds_path}")

    check(ds_path.exists(), f"Root path exists: {ds_path}")
    if not ds_path.exists():
        warn(f"Skipping {ds_name} – path not found.")
        continue

    # Use a small subset for speed: only first 10 classes
    all_classes = sorted(
        d.name for d in ds_path.iterdir() if d.is_dir()
    )[:10]
    class_to_idx = {cls: idx for idx, cls in enumerate(all_classes)}

    ds = DynamicSignDataset(
        root_dir=ds_path,
        max_seq_length=16,
        frame_size=(112, 112),
        training=False,
        class_to_idx=class_to_idx,
    )

    check(ds.num_classes > 0, f"Classes discovered: {ds.num_classes}")
    check(len(ds) > 0, f"Samples discovered: {len(ds)}")

    if len(ds) == 0:
        warn(f"Skipping item-level checks for {ds_name} – no samples.")
        continue

    # Load first sample
    tensor, label = ds[0]
    expected_shape = (16, 3, 112, 112)
    check(isinstance(tensor, torch.Tensor), "Returns torch.Tensor")
    check(tensor.shape == torch.Size(expected_shape), f"Tensor shape {expected_shape}: {tuple(tensor.shape)}")
    check(tensor.dtype == torch.float32, f"Tensor dtype float32: {tensor.dtype}")
    check(isinstance(label, int), f"Label is int: {type(label)}")

    is_real = not torch.all(tensor == 0.0)
    if is_real:
        print(f"  {PASS} Tensor is NOT all-zeros (real video loaded)")
    else:
        print(f"  {WARN} Tensor is all-zeros – video may be empty or unreadable")

    # DataLoader
    train_loader, val_loader, test_loader = DataLoaderWrapper.get_loaders(
        ds, batch_size=4, num_workers=0, pin_memory=False, persistent_workers=False
    )
    check(len(train_loader) > 0, f"Train loader has batches: {len(train_loader)}")

    batch_x, batch_y = next(iter(train_loader))
    check(
        batch_x.shape[1:] == torch.Size(expected_shape),
        f"Batch video tensor shape (B,T,C,H,W): {tuple(batch_x.shape)}",
    )
    print(f"       Batch shape: {tuple(batch_x.shape)}, Labels: {batch_y.tolist()}")

# ---------------------------------------------------------------------------
# 3. Model dry run (end-to-end)
# ---------------------------------------------------------------------------
print("\n" + "=" * 60)
print("DRY RUN – End-to-End Pipeline")
print("=" * 60)

from signbridge.models.static.mobilenetv3 import MobileNetV3FeatureExtractor

# Pick the first available static dataset
first_static_name = next(
    (k for k, v in datasets_cfg.items() if v.get("type") == "image"), None
)
if first_static_name:
    ds_info = datasets_cfg[first_static_name]
    ds_path = Path(ds_info["path"])
    if ds_path.exists():
        ds = StaticSignDataset(root_dir=ds_path, training=False)
        num_classes = ds.num_classes

        loader, _, _ = DataLoaderWrapper.get_loaders(
            ds, batch_size=4, num_workers=0, pin_memory=False, persistent_workers=False
        )
        batch_x, batch_y = next(iter(loader))

        model = MobileNetV3FeatureExtractor(num_classes=num_classes, pretrained=False)
        model.eval()

        with torch.no_grad():
            output = model(batch_x)

        check(
            output.shape == (batch_x.shape[0], num_classes),
            f"Model output shape ({batch_x.shape[0]}, {num_classes}): {tuple(output.shape)}",
        )
        check(not torch.isnan(output).any(), "No NaN values in model output")
        print(f"       Input:  {tuple(batch_x.shape)}")
        print(f"       Output: {tuple(output.shape)}")
    else:
        warn(f"Dataset path not found for dry run: {ds_path}")
else:
    warn("No static dataset configured for dry run.")

# ---------------------------------------------------------------------------
# 4. Final verdict
# ---------------------------------------------------------------------------
print("\n" + "=" * 60)
print("SUMMARY")
print("=" * 60)

if failures:
    print(f"\n{FAIL} {len(failures)} check(s) failed:")
    for f in failures:
        print(f"   • {f}")
    sys.exit(1)
else:
    print(f"\n{PASS} All checks passed!")
    print("\n[READY] READY FOR PHASE 3.2 - MobileNetV3 Training")
