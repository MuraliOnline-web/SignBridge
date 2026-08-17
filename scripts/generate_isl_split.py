#!/usr/bin/env python3
"""
ISL Alphabet Leakage-Safe Split Generator.

Generates a persistent, deterministic, duplicate-safe train/val/test split
for the ISL Alphabet dataset (26 valid classes: 'a' to 'z').

Guarantees:
  1. The '{' class is explicitly excluded.
  2. All duplicate images sharing an identical content hash are placed in the SAME split.
  3. No duplicate content hash crosses split boundaries:
     Hash(Train) ∩ Hash(Val) = ∅
     Hash(Train) ∩ Hash(Test) = ∅
     Hash(Val) ∩ Hash(Test) = ∅
  4. Class stratification is preserved with an ~80/10/10 target split ratio per class.
  5. Splitting is 100% deterministic and reproducible via random seed 42.
  6. Source dataset files on disk are NOT copied, moved, modified, or deleted.

Outputs:
  configs/splits/isl_alphabet_split.json
"""

from __future__ import annotations

import hashlib
import json
import logging
import random
import string
import sys
from collections import Counter, defaultdict
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Dict, List, Set, Tuple

from signbridge.constants import CONFIG_DIR
from signbridge.logger import setup_logger
from signbridge.utils.config_utils import load_yaml_config

logger = setup_logger(__name__)

VALID_CLASSES: List[str] = list(string.ascii_lowercase)
EXCLUDED_CLASSES: Set[str] = {"{"}
RANDOM_SEED: int = 42
TRAIN_RATIO: float = 0.8
VAL_RATIO: float = 0.1
TEST_RATIO: float = 0.1


def compute_file_hash(file_path: Path) -> str:
    """Computes MD5 hash of raw file bytes."""
    hasher = hashlib.md5()
    with open(file_path, "rb") as f:
        while chunk := f.read(65536):
            hasher.update(chunk)
    return hasher.hexdigest()


def generate_isl_split(
    dataset_root: Path | str | None = None,
    output_path: Path | str | None = None,
    seed: int = RANDOM_SEED,
    train_ratio: float = TRAIN_RATIO,
    val_ratio: float = VAL_RATIO,
    test_ratio: float = TEST_RATIO,
) -> Dict[str, Any]:
    """
    Generates and saves the leakage-safe grouped split manifest for ISL Alphabet.
    """
    if dataset_root is None:
        cfg = load_yaml_config(CONFIG_DIR / "dataset.yaml")
        dataset_root = Path(cfg["isl_alphabet"]["path"])
    else:
        dataset_root = Path(dataset_root)

    if output_path is None:
        output_path = CONFIG_DIR / "splits" / "isl_alphabet_split.json"
    else:
        output_path = Path(output_path)

    if not dataset_root.exists():
        raise FileNotFoundError(f"ISL Alphabet root directory does not exist: {dataset_root}")

    logger.info("Starting ISL Alphabet split generation from: %s", dataset_root)
    logger.info("Target classes: 26 (a-z). Excluded classes: %s", EXCLUDED_CLASSES)
    logger.info("Split ratios: Train=%.2f, Val=%.2f, Test=%.2f. Random seed: %d", train_ratio, val_ratio, test_ratio, seed)

    class_to_idx: Dict[str, int] = {cls: idx for idx, cls in enumerate(VALID_CLASSES)}
    class_groups: Dict[str, Dict[str, List[Path]]] = defaultdict(lambda: defaultdict(list))
    total_images_scanned = 0

    for cls in VALID_CLASSES:
        cls_dir = dataset_root / cls
        if not cls_dir.exists():
            raise FileNotFoundError(f"Required class directory missing: {cls_dir}")

        image_files = sorted(
            f for f in cls_dir.iterdir()
            if f.is_file() and f.suffix.lower() in {".jpg", ".jpeg", ".png"} and f.stat().st_size > 0
        )

        for img_path in image_files:
            file_hash = compute_file_hash(img_path)
            class_groups[cls][file_hash].append(img_path)
            total_images_scanned += 1

    logger.info("Scanned %d valid images across %d classes.", total_images_scanned, len(VALID_CLASSES))

    splits: Dict[str, List[Dict[str, Any]]] = {
        "train": [],
        "val": [],
        "test": [],
    }
    per_class_counts: Dict[str, Dict[str, int]] = {}

    train_hashes: Set[str] = set()
    val_hashes: Set[str] = set()
    test_hashes: Set[str] = set()

    for cls in VALID_CLASSES:
        groups_dict = class_groups[cls]
        # Sort groups deterministically by hash key
        sorted_hashes = sorted(groups_dict.keys())
        groups_list = [groups_dict[h] for h in sorted_hashes]

        # Shuffle groups deterministically using seeded RNG salted by class
        cls_rng = random.Random(seed + ord(cls))
        cls_rng.shuffle(groups_list)

        cls_total = sum(len(g) for g in groups_list)
        target_train = int(cls_total * train_ratio)
        target_val = int(cls_total * val_ratio)
        target_test = cls_total - target_train - target_val

        c_train: List[Path] = []
        c_val: List[Path] = []
        c_test: List[Path] = []

        for group in groups_list:
            t_need = max(0, target_train - len(c_train))
            v_need = max(0, target_val - len(c_val))
            te_need = max(0, target_test - len(c_test))

            if t_need > 0 and len(c_train) + len(group) <= target_train + 2:
                c_train.extend(group)
            elif v_need > 0 and len(c_val) + len(group) <= target_val + 2:
                c_val.extend(group)
            elif te_need > 0 and len(c_test) + len(group) <= target_test + 2:
                c_test.extend(group)
            else:
                deficits = [
                    (target_train - len(c_train), c_train),
                    (target_val - len(c_val), c_val),
                    (target_test - len(c_test), c_test),
                ]
                deficits.sort(key=lambda x: x[0], reverse=True)
                deficits[0][1].extend(group)

        # Store entries
        for p in c_train:
            h = compute_file_hash(p)
            train_hashes.add(h)
            rel_path = f"{cls}/{p.name}"
            splits["train"].append({
                "path": rel_path,
                "class": cls,
                "label": class_to_idx[cls],
                "hash": h,
            })

        for p in c_val:
            h = compute_file_hash(p)
            val_hashes.add(h)
            rel_path = f"{cls}/{p.name}"
            splits["val"].append({
                "path": rel_path,
                "class": cls,
                "label": class_to_idx[cls],
                "hash": h,
            })

        for p in c_test:
            h = compute_file_hash(p)
            test_hashes.add(h)
            rel_path = f"{cls}/{p.name}"
            splits["test"].append({
                "path": rel_path,
                "class": cls,
                "label": class_to_idx[cls],
                "hash": h,
            })

        per_class_counts[cls] = {
            "train": len(c_train),
            "val": len(c_val),
            "test": len(c_test),
            "total": len(c_train) + len(c_val) + len(c_test),
        }

    # Mandatory Leakage Verification
    overlap_tv = train_hashes & val_hashes
    overlap_tt = train_hashes & test_hashes
    overlap_vt = val_hashes & test_hashes

    if overlap_tv or overlap_tt or overlap_vt:
        raise RuntimeError(
            f"Data leakage detected in generated split! "
            f"Train ∩ Val: {len(overlap_tv)}, Train ∩ Test: {len(overlap_tt)}, Val ∩ Test: {len(overlap_vt)}"
        )

    manifest_data: Dict[str, Any] = {
        "metadata": {
            "dataset_name": "isl_alphabet",
            "dataset_type": "image",
            "created_at": datetime.now(timezone.utc).isoformat(),
            "generator_script": "scripts/generate_isl_split.py",
            "random_seed": seed,
            "target_split_ratios": {
                "train": train_ratio,
                "val": val_ratio,
                "test": test_ratio,
            },
            "num_classes": len(VALID_CLASSES),
            "classes": VALID_CLASSES,
            "class_to_idx": class_to_idx,
            "total_samples": total_images_scanned,
            "split_counts": {
                "train": len(splits["train"]),
                "val": len(splits["val"]),
                "test": len(splits["test"]),
            },
            "leakage_verification": {
                "train_val_hash_overlap": len(overlap_tv),
                "train_test_hash_overlap": len(overlap_tt),
                "val_test_hash_overlap": len(overlap_vt),
                "is_leakage_free": True,
            },
        },
        "per_class_counts": per_class_counts,
        "splits": splits,
    }

    output_path.parent.mkdir(parents=True, exist_ok=True)
    with open(output_path, "w", encoding="utf-8") as f:
        json.dump(manifest_data, f, indent=2)

    logger.info("Successfully generated split manifest at: %s", output_path)
    logger.info("Split counts: Train=%d, Val=%d, Test=%d (Total=%d)",
                len(splits["train"]), len(splits["val"]), len(splits["test"]), total_images_scanned)
    logger.info("Leakage verification PASSED: 0 overlapping hashes.")

    return manifest_data


if __name__ == "__main__":
    generate_isl_split()
