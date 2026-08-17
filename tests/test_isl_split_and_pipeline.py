"""
Unit tests for ISL Alphabet leakage-safe split generation, '{' exclusion,
manifest loading, and DataLoaderWrapper pipeline integration.
"""

import sys
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

import json
import hashlib
import tempfile
import pytest
import torch

from signbridge.constants import CONFIG_DIR
from signbridge.data.dataset import StaticSignDataset, DataLoaderWrapper
from signbridge.utils.config_utils import load_yaml_config
from scripts.generate_isl_split import generate_isl_split, VALID_CLASSES, EXCLUDED_CLASSES


@pytest.fixture(scope="module")
def dataset_config():
    return load_yaml_config(CONFIG_DIR / "dataset.yaml")


@pytest.fixture(scope="module")
def isl_root(dataset_config):
    return Path(dataset_config["isl_alphabet"]["path"])


@pytest.fixture(scope="module")
def manifest_path():
    return CONFIG_DIR / "splits" / "isl_alphabet_split.json"


@pytest.fixture(scope="module")
def manifest_data(manifest_path):
    assert manifest_path.exists(), f"Manifest file missing at {manifest_path}"
    with open(manifest_path, "r", encoding="utf-8") as f:
        return json.load(f)


def test_brace_directory_excluded_from_discovery(isl_root):
    """Verifies that '{' is not discovered when StaticSignDataset discovers classes."""
    ds = StaticSignDataset(isl_root, split=None, split_file=None)
    assert "{" not in ds.classes
    assert "{" not in ds.class_to_idx
    assert len(ds.classes) == 26
    assert ds.classes == VALID_CLASSES


def test_manifest_structure_and_counts(manifest_data):
    """Verifies overall manifest structure, class count, and exact sample totals."""
    meta = manifest_data["metadata"]
    assert meta["dataset_name"] == "isl_alphabet"
    assert meta["num_classes"] == 26
    assert meta["classes"] == VALID_CLASSES
    assert meta["total_samples"] == 31200
    assert "{" not in meta["classes"]

    splits = manifest_data["splits"]
    train_count = len(splits["train"])
    val_count = len(splits["val"])
    test_count = len(splits["test"])

    assert train_count + val_count + test_count == 31200
    # Expected approximate 80/10/10 counts
    assert 24900 <= train_count <= 25100
    assert 3050 <= val_count <= 3200
    assert 3050 <= test_count <= 3200


def test_manifest_entries_exist_on_disk(isl_root, manifest_data):
    """Verifies that all entries in manifest point to real, non-empty files."""
    for split_name in ("train", "val", "test"):
        for entry in manifest_data["splits"][split_name]:
            assert not entry["path"].startswith("{")
            full_path = isl_root / entry["path"]
            assert full_path.exists(), f"Image not found: {full_path}"
            assert full_path.stat().st_size > 0


def test_zero_leakage_across_splits(manifest_data):
    """Mandatory verification: zero duplicate hash overlap across Train, Val, Test."""
    train_hashes = set(item["hash"] for item in manifest_data["splits"]["train"])
    val_hashes = set(item["hash"] for item in manifest_data["splits"]["val"])
    test_hashes = set(item["hash"] for item in manifest_data["splits"]["test"])

    assert len(train_hashes & val_hashes) == 0, "Leakage detected between Train and Val!"
    assert len(train_hashes & test_hashes) == 0, "Leakage detected between Train and Test!"
    assert len(val_hashes & test_hashes) == 0, "Leakage detected between Val and Test!"


def test_duplicate_group_integrity(manifest_data):
    """Verifies that all files belonging to a duplicate group reside in the SAME split."""
    hash_to_splits = {}
    for split_name in ("train", "val", "test"):
        for item in manifest_data["splits"][split_name]:
            h = item["hash"]
            if h not in hash_to_splits:
                hash_to_splits[h] = set()
            hash_to_splits[h].add(split_name)

    for h, split_set in hash_to_splits.items():
        assert len(split_set) == 1, f"Hash {h} is split across multiple splits: {split_set}"


def test_per_class_balance(manifest_data):
    """Verifies that all 26 classes have exact 1200 images and balanced splits."""
    per_class = manifest_data["per_class_counts"]
    assert len(per_class) == 26

    for cls in VALID_CLASSES:
        counts = per_class[cls]
        assert counts["total"] == 1200
        assert 950 <= counts["train"] <= 970
        assert 115 <= counts["val"] <= 125
        assert 115 <= counts["test"] <= 125


def test_static_sign_dataset_split_loading(isl_root, manifest_path):
    """Verifies that StaticSignDataset loads exact split sizes matching manifest."""
    train_ds = StaticSignDataset(isl_root, split="train", split_file=manifest_path, training=True)
    val_ds = StaticSignDataset(isl_root, split="val", split_file=manifest_path, training=False)
    test_ds = StaticSignDataset(isl_root, split="test", split_file=manifest_path, training=False)

    assert len(train_ds) + len(val_ds) + len(test_ds) == 31200
    assert train_ds.num_classes == 26
    assert val_ds.num_classes == 26
    assert test_ds.num_classes == 26

    # Test sample loading and tensor shapes
    img_tensor, label = train_ds[0]
    assert isinstance(img_tensor, torch.Tensor)
    assert img_tensor.shape == (3, 224, 224)
    assert 0 <= label < 26


def test_data_loader_wrapper_manifest_loaders(isl_root, manifest_path):
    """Verifies DataLoaderWrapper creates valid loaders with exact manifest counts."""
    train_loader, val_loader, test_loader = DataLoaderWrapper.get_manifest_loaders(
        root_dir=isl_root,
        split_file=manifest_path,
        batch_size=16,
        num_workers=0,
        pin_memory=False,
    )

    assert len(train_loader.dataset) + len(val_loader.dataset) + len(test_loader.dataset) == 31200
    # Fetch 1 batch from train loader to verify batch tensor shape
    batch_x, batch_y = next(iter(train_loader))
    assert batch_x.shape == (16, 3, 224, 224)
    assert batch_y.shape == (16,)
    assert batch_y.max() < 26


def test_split_reproducibility_with_seed(isl_root):
    """Tests that re-running generator with seed 42 produces 100% identical splits."""
    with tempfile.TemporaryDirectory() as tmp_dir:
        tmp_manifest = Path(tmp_dir) / "test_split.json"
        data1 = generate_isl_split(dataset_root=isl_root, output_path=tmp_manifest, seed=42)

        tmp_manifest2 = Path(tmp_dir) / "test_split2.json"
        data2 = generate_isl_split(dataset_root=isl_root, output_path=tmp_manifest2, seed=42)

        assert data1["splits"]["train"] == data2["splits"]["train"]
        assert data1["splits"]["val"] == data2["splits"]["val"]
        assert data1["splits"]["test"] == data2["splits"]["test"]
