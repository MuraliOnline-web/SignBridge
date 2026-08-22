"""
Production-ready dataset implementations for the SignBridge project.

Replaces all placeholder skeleton implementations with real file I/O,
class discovery, image/video loading, preprocessing, and augmentation.

All dataset paths are read exclusively from configs/dataset.yaml.
"""

import json
import logging
from pathlib import Path
from typing import Callable, Dict, List, Optional, Tuple, Set

import cv2
import numpy as np
import pandas as pd
import torch
from PIL import Image
from torch.utils.data import DataLoader, Dataset

from signbridge.constants import CONFIG_DIR, IMAGE_EXTENSIONS, VIDEO_EXTENSIONS
from signbridge.utils.config_utils import load_yaml_config

logger = logging.getLogger(__name__)

# ---------------------------------------------------------------------------
# Supported formats (extend paths.py if needed)
# ---------------------------------------------------------------------------
_IMAGE_EXTENSIONS: frozenset[str] = frozenset(
    {".jpg", ".jpeg", ".png", ".bmp", ".tiff", ".webp"}
)
_VIDEO_EXTENSIONS: frozenset[str] = frozenset(
    {".mp4", ".avi", ".mov", ".mkv", ".MP4", ".AVI", ".MOV"}
)


# ---------------------------------------------------------------------------
# Dataset config helper
# ---------------------------------------------------------------------------

def _get_dataset_config() -> Dict:
    """Loads and returns the dataset YAML configuration."""
    cfg_path = CONFIG_DIR / "dataset.yaml"
    return load_yaml_config(cfg_path)


# ---------------------------------------------------------------------------
# StaticSignDataset – production implementation
# ---------------------------------------------------------------------------

class StaticSignDataset(Dataset):
    """
    Production dataset for static image sign language data.

    Supports ASL Alphabet, ISL Alphabet, and ISL-CSLTR (pre-extracted frames).
    Reads class-labelled images from an ImageFolder-style directory structure:
        <root>/<class_name>/<image_file>
    or loads directly from a persistent split manifest JSON file.

    Args:
        root_dir:           Path to the root directory containing one folder per class.
        split:              Optional split name ('train', 'val', 'test', or None for full).
        split_file:         Optional path to a persistent split manifest JSON.
        classes:            Optional whitelist of class names to include.
        exclude_classes:    Optional blacklist of class names to exclude (e.g. ['{']).
        transform:          Optional callable applied to the loaded PIL Image tensor.
        training:           If True, applies data augmentation in addition to base
                            preprocessing.  If False, only resizing and normalisation
                            are applied.
        image_size:         Target spatial size ``(H, W)`` after resizing.
        class_to_idx:       Optional pre-built ``{class_name: idx}`` mapping.
                            Useful when combining multiple splits.
        dataframe:          Legacy compatibility parameter (ignored).
    """

    def __init__(
        self,
        root_dir: Path | str,
        split: Optional[str] = None,
        split_file: Optional[Path | str] = None,
        classes: Optional[List[str]] = None,
        exclude_classes: Optional[List[str]] = None,
        transform: Optional[Callable] = None,
        training: bool = True,
        image_size: Tuple[int, int] = (224, 224),
        class_to_idx: Optional[Dict[str, int]] = None,
        dataframe: Optional[pd.DataFrame] = None,
    ) -> None:
        self.root_dir = Path(root_dir)
        self.split = split
        self.external_transform = transform
        self.training = training
        self.image_size = image_size

        # Read preprocessing config
        cfg = _get_dataset_config()
        pre_cfg = cfg.get("preprocessing", {})
        self.mean: List[float] = pre_cfg.get("mean", [0.485, 0.456, 0.406])
        self.std: List[float] = pre_cfg.get("std", [0.229, 0.224, 0.225])

        # Auto-detect config for this dataset root if available
        matched_ds_cfg = self._find_dataset_config(cfg)
        if split_file is None and matched_ds_cfg and "split_file" in matched_ds_cfg:
            split_file = Path(matched_ds_cfg["split_file"])
            if not split_file.is_absolute():
                split_file = CONFIG_DIR.parent / split_file
        if classes is None and matched_ds_cfg:
            classes = matched_ds_cfg.get("classes")
        if exclude_classes is None and matched_ds_cfg:
            exclude_classes = matched_ds_cfg.get("exclude_classes")

        self.split_file = Path(split_file) if split_file is not None else None
        self.specified_classes = classes
        self.exclude_classes: Set[str] = set(exclude_classes) if exclude_classes else set()

        # Build class mapping and sample manifest
        if self.split_file is not None and self.split_file.exists():
            self.class_to_idx, self.samples = self._load_from_manifest(
                self.split_file, self.split
            )
        else:
            if class_to_idx is not None:
                self.class_to_idx = class_to_idx
            else:
                self.class_to_idx = self._discover_classes()
            self.samples = self._build_manifest()

        self.idx_to_class: Dict[int, str] = {v: k for k, v in self.class_to_idx.items()}

        logger.info(
            "StaticSignDataset: root=%s  split=%s  classes=%d  samples=%d  training=%s",
            self.root_dir,
            self.split,
            len(self.class_to_idx),
            len(self.samples),
            self.training,
        )

    # ------------------------------------------------------------------
    # Public properties
    # ------------------------------------------------------------------

    @property
    def classes(self) -> List[str]:
        """Sorted list of class names."""
        return sorted(self.class_to_idx.keys())

    @property
    def num_classes(self) -> int:
        """Number of discovered classes."""
        return len(self.class_to_idx)

    # ------------------------------------------------------------------
    # Discovery helpers
    # ------------------------------------------------------------------

    def _find_dataset_config(self, cfg: Dict) -> Optional[Dict]:
        """Finds the dataset section in dataset.yaml matching self.root_dir."""
        for key in ("asl", "isl_alphabet", "isl_csltr", "wlasl"):
            section = cfg.get(key, {})
            if isinstance(section, dict) and "path" in section:
                try:
                    if Path(section["path"]).resolve() == self.root_dir.resolve():
                        return section
                except Exception:
                    pass
        return None

    def _load_from_manifest(
        self, split_file: Path, split: Optional[str]
    ) -> Tuple[Dict[str, int], List[Tuple[Path, int]]]:
        """Loads sample paths and labels from a split manifest JSON file."""
        with open(split_file, "r", encoding="utf-8") as f:
            manifest = json.load(f)

        meta = manifest.get("metadata", manifest)
        class_to_idx: Dict[str, int] = meta.get("class_to_idx", {})
        if not class_to_idx and "classes" in meta:
            class_to_idx = {cls: idx for idx, cls in enumerate(meta["classes"])}

        samples: List[Tuple[Path, int]] = []
        splits_data = manifest.get("splits", {})

        if split is not None:
            if split not in splits_data:
                raise ValueError(
                    f"Requested split '{split}' not found in manifest {split_file}. "
                    f"Available splits: {list(splits_data.keys())}"
                )
            items = splits_data[split]
        else:
            items = []
            for s_name in ("train", "val", "test"):
                items.extend(splits_data.get(s_name, []))

        for entry in items:
            rel_path = entry.get("path")
            cls_name = entry.get("class")
            label_idx = entry.get("label", class_to_idx.get(cls_name))

            full_path = self.root_dir / rel_path
            if not full_path.exists():
                logger.warning("Manifest image not found on disk: %s", full_path)
                continue
            samples.append((full_path, int(label_idx)))

        return class_to_idx, samples

    def _discover_classes(self) -> Dict[str, int]:
        """Returns an alphabetically-sorted ``{class_name: idx}`` mapping."""
        if not self.root_dir.exists():
            logger.error("Dataset root does not exist: %s", self.root_dir)
            return {}

        class_dirs = [
            d.name for d in self.root_dir.iterdir() if d.is_dir()
        ]

        if self.specified_classes:
            class_dirs = [d for d in class_dirs if d in self.specified_classes]
        if self.exclude_classes:
            class_dirs = [d for d in class_dirs if d not in self.exclude_classes]

        class_dirs = sorted(class_dirs)

        if not class_dirs:
            logger.warning("No class sub-directories found in %s", self.root_dir)

        return {cls: idx for idx, cls in enumerate(class_dirs)}

    def _build_manifest(self) -> List[Tuple[Path, int]]:
        """Scans every class directory and collects valid image paths."""
        samples: List[Tuple[Path, int]] = []

        for class_name, label_idx in self.class_to_idx.items():
            class_dir = self.root_dir / class_name
            if not class_dir.exists():
                logger.warning("Class directory missing: %s", class_dir)
                continue

            for file_path in sorted(class_dir.iterdir()):
                if not file_path.is_file():
                    continue
                if file_path.suffix.lower() not in _IMAGE_EXTENSIONS:
                    continue
                if file_path.stat().st_size == 0:
                    logger.warning("Empty (corrupted) file skipped: %s", file_path)
                    continue
                samples.append((file_path, label_idx))

        if not samples:
            logger.warning(
                "StaticSignDataset: No valid images found under %s", self.root_dir
            )
        return samples

    # ------------------------------------------------------------------
    # Transforms
    # ------------------------------------------------------------------

    def _preprocess(self, image: np.ndarray) -> torch.Tensor:
        """
        Converts a BGR OpenCV ndarray to a normalised float32 tensor.

        Steps:
          1. BGR → RGB
          2. Resize to ``self.image_size``
          3. Convert to ``float32`` in [0, 1]
          4. Normalise with ImageNet mean/std
          5. Transpose HWC → CHW
        """
        image = cv2.cvtColor(image, cv2.COLOR_BGR2RGB)
        image = cv2.resize(image, (self.image_size[1], self.image_size[0]))
        image = image.astype(np.float32) / 255.0

        mean = np.array(self.mean, dtype=np.float32)
        std = np.array(self.std, dtype=np.float32)
        image = (image - mean) / std

        # HWC → CHW
        tensor = torch.from_numpy(image.transpose(2, 0, 1))
        return tensor

    def _augment(self, image: np.ndarray) -> np.ndarray:
        """
        Applies simple augmentation on a BGR ndarray (training only).

        Augmentations:
          - Random horizontal flip (50 % chance)
          - Random brightness/contrast jitter (±20 %)
          - Optional random rotation (±10°)
        """
        # Horizontal flip
        if np.random.random() < 0.5:
            image = cv2.flip(image, 1)

        # Brightness / contrast
        alpha = 1.0 + np.random.uniform(-0.2, 0.2)  # contrast
        beta = np.random.uniform(-20, 20)             # brightness shift
        image = np.clip(alpha * image.astype(np.float32) + beta, 0, 255).astype(
            np.uint8
        )

        # Random rotation ±10°
        if np.random.random() < 0.3:
            h, w = image.shape[:2]
            angle = np.random.uniform(-10, 10)
            M = cv2.getRotationMatrix2D((w / 2, h / 2), angle, 1.0)
            image = cv2.warpAffine(image, M, (w, h), borderMode=cv2.BORDER_REFLECT)

        return image

    # ------------------------------------------------------------------
    # Dataset protocol
    # ------------------------------------------------------------------

    def __len__(self) -> int:
        return len(self.samples)

    def __getitem__(self, idx: int) -> Tuple[torch.Tensor, int]:
        file_path, label_idx = self.samples[idx]

        # Load
        try:
            image = cv2.imread(str(file_path))
            if image is None:
                raise IOError(f"cv2.imread returned None for {file_path}")
        except Exception as exc:
            logger.warning("Failed to load image %s: %s – using blank frame.", file_path, exc)
            image = np.zeros(
                (self.image_size[0], self.image_size[1], 3), dtype=np.uint8
            )

        # Augment (training only)
        if self.training:
            image = self._augment(image)

        # Preprocess → tensor
        tensor = self._preprocess(image)

        # Optional caller-supplied transform (applied after our pipeline)
        if self.external_transform is not None:
            tensor = self.external_transform(tensor)

        return tensor, label_idx


# ---------------------------------------------------------------------------
# DynamicSignDataset – production implementation
# ---------------------------------------------------------------------------

class DynamicSignDataset(Dataset):
    """
    Production dataset for dynamic (video) sign language data.

    Supports WLASL (MP4 videos in ``<root>/<class_name>/<video>.mp4``).

    For each sample the dataset:
      1. Loads the video with OpenCV.
      2. Uniformly samples ``max_seq_length`` frames.
      3. Resizes each frame to ``(frame_h, frame_w)``.
      4. Normalises and converts to a float32 tensor of shape
         ``(max_seq_length, C, H, W)``.

    Args:
        root_dir:       Path to root directory with one sub-folder per class.
        max_seq_length: Fixed temporal length (frames are padded/truncated).
        frame_size:     Spatial size ``(H, W)`` of each extracted frame.
        training:       If True, frame-level augmentation is applied.
        class_to_idx:   Optional pre-built mapping.
        dataframe:      Legacy parameter (ignored).
    """

    def __init__(
        self,
        root_dir: Path | str,
        max_seq_length: int = 30,
        frame_size: Tuple[int, int] = (224, 224),
        training: bool = True,
        class_to_idx: Optional[Dict[str, int]] = None,
        dataframe: Optional[pd.DataFrame] = None,
    ) -> None:
        self.root_dir = Path(root_dir)
        self.max_seq_length = max_seq_length
        self.frame_size = frame_size
        self.training = training

        # Read preprocessing config
        cfg = _get_dataset_config()
        pre_cfg = cfg.get("preprocessing", {})
        self.mean: List[float] = pre_cfg.get("mean", [0.485, 0.456, 0.406])
        self.std: List[float] = pre_cfg.get("std", [0.229, 0.224, 0.225])

        # Class discovery
        if class_to_idx is not None:
            self.class_to_idx = class_to_idx
        else:
            self.class_to_idx = self._discover_classes()

        self.idx_to_class: Dict[int, str] = {v: k for k, v in self.class_to_idx.items()}

        # Build manifest
        self.samples: List[Tuple[Path, int]] = self._build_manifest()

        logger.info(
            "DynamicSignDataset: root=%s  classes=%d  samples=%d  seq_len=%d  training=%s",
            self.root_dir,
            len(self.class_to_idx),
            len(self.samples),
            self.max_seq_length,
            self.training,
        )

    # ------------------------------------------------------------------
    # Public properties
    # ------------------------------------------------------------------

    @property
    def classes(self) -> List[str]:
        return sorted(self.class_to_idx.keys())

    @property
    def num_classes(self) -> int:
        return len(self.class_to_idx)

    # ------------------------------------------------------------------
    # Discovery helpers
    # ------------------------------------------------------------------

    def _discover_classes(self) -> Dict[str, int]:
        if not self.root_dir.exists():
            logger.error("Dataset root does not exist: %s", self.root_dir)
            return {}
        class_dirs = sorted(
            d.name for d in self.root_dir.iterdir() if d.is_dir()
        )
        if not class_dirs:
            logger.warning("No class sub-directories found in %s", self.root_dir)
        return {cls: idx for idx, cls in enumerate(class_dirs)}

    def _build_manifest(self) -> List[Tuple[Path, int]]:
        """Scans every class directory and collects valid video paths."""
        samples: List[Tuple[Path, int]] = []

        for class_name, label_idx in self.class_to_idx.items():
            class_dir = self.root_dir / class_name
            if not class_dir.exists():
                logger.warning("Class directory missing: %s", class_dir)
                continue

            for file_path in sorted(class_dir.iterdir()):
                if not file_path.is_file():
                    continue
                if file_path.suffix.lower() not in _VIDEO_EXTENSIONS:
                    continue
                if file_path.stat().st_size == 0:
                    logger.warning("Empty video skipped: %s", file_path)
                    continue
                samples.append((file_path, label_idx))

        if not samples:
            logger.warning(
                "DynamicSignDataset: No valid videos found under %s", self.root_dir
            )
        return samples

    # ------------------------------------------------------------------
    # Frame extraction helpers
    # ------------------------------------------------------------------

    def _load_video_frames(self, video_path: Path) -> List[np.ndarray]:
        """
        Loads all frames from a video file.

        Returns:
            List of BGR ndarray frames.  Empty list on error.
        """
        cap = cv2.VideoCapture(str(video_path))
        if not cap.isOpened():
            logger.warning("Cannot open video: %s", video_path)
            return []

        frames: List[np.ndarray] = []
        while True:
            ret, frame = cap.read()
            if not ret:
                break
            frames.append(frame)
        cap.release()
        return frames

    def _sample_frames(self, frames: List[np.ndarray]) -> List[np.ndarray]:
        """
        Uniformly samples exactly ``max_seq_length`` frames.

        If the video has fewer frames than ``max_seq_length``, the last
        frame is repeated to pad the sequence.
        """
        total = len(frames)
        if total == 0:
            return []

        if total >= self.max_seq_length:
            indices = np.linspace(0, total - 1, self.max_seq_length, dtype=int)
            return [frames[i] for i in indices]

        # Padding: repeat last frame
        sampled = list(frames)
        while len(sampled) < self.max_seq_length:
            sampled.append(frames[-1])
        return sampled

    def _preprocess_frame(self, frame: np.ndarray) -> np.ndarray:
        """Resizes a BGR frame and converts to normalised float32 RGB."""
        frame = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
        frame = cv2.resize(frame, (self.frame_size[1], self.frame_size[0]))
        frame = frame.astype(np.float32) / 255.0
        mean = np.array(self.mean, dtype=np.float32)
        std = np.array(self.std, dtype=np.float32)
        frame = (frame - mean) / std
        return frame  # HWC float32

    def _augment_frame(self, frame: np.ndarray) -> np.ndarray:
        """Applies a single random horizontal flip to all frames consistently."""
        # Flip is decided per-sample (outside this method) and applied uniformly
        return cv2.flip(frame, 1)

    # ------------------------------------------------------------------
    # Dataset protocol
    # ------------------------------------------------------------------

    def __len__(self) -> int:
        return len(self.samples)

    def __getitem__(self, idx: int) -> Tuple[torch.Tensor, int]:
        video_path, label_idx = self.samples[idx]

        frames = self._load_video_frames(video_path)

        if not frames:
            logger.warning(
                "Empty frame list for %s – returning zero tensor.", video_path
            )
            tensor = torch.zeros(
                self.max_seq_length, 3, self.frame_size[0], self.frame_size[1]
            )
            return tensor, label_idx

        sampled = self._sample_frames(frames)

        # Decide augmentation flag for this sample
        do_flip = self.training and np.random.random() < 0.5

        processed: List[np.ndarray] = []
        for frame in sampled:
            if do_flip:
                frame = self._augment_frame(frame)
            processed.append(self._preprocess_frame(frame))

        # Stack → (T, H, W, C) → (T, C, H, W)
        stacked = np.stack(processed, axis=0)          # (T, H, W, C)
        stacked = stacked.transpose(0, 3, 1, 2)        # (T, C, H, W)
        tensor = torch.from_numpy(stacked)

        return tensor, label_idx


# ---------------------------------------------------------------------------
# DataLoaderWrapper – production implementation
# ---------------------------------------------------------------------------

class DataLoaderWrapper:
    """
    Factory that creates train / val / test DataLoader objects from a Dataset or manifest.

    Split ratios are read from ``configs/dataset.yaml`` when available,
    otherwise the defaults (80/10/10) are used.
    """

    @staticmethod
    def get_manifest_loaders(
        root_dir: Path | str,
        split_file: Optional[Path | str] = None,
        batch_size: int = 32,
        num_workers: int = 2,
        pin_memory: bool = True,
        persistent_workers: bool = True,
        image_size: Tuple[int, int] = (224, 224),
    ) -> Tuple[DataLoader, DataLoader, DataLoader]:
        """
        Creates train / val / test DataLoaders directly from a persistent split manifest.
        Guarantees zero data leakage and identical deterministic splits across all runs.
        """
        _persist = persistent_workers and num_workers > 0

        train_ds = StaticSignDataset(
            root_dir=root_dir,
            split="train",
            split_file=split_file,
            training=True,
            image_size=image_size,
        )
        val_ds = StaticSignDataset(
            root_dir=root_dir,
            split="val",
            split_file=split_file,
            training=False,
            image_size=image_size,
        )
        test_ds = StaticSignDataset(
            root_dir=root_dir,
            split="test",
            split_file=split_file,
            training=False,
            image_size=image_size,
        )

        train_loader = DataLoader(
            train_ds,
            batch_size=batch_size,
            shuffle=True,
            num_workers=num_workers,
            pin_memory=pin_memory,
            persistent_workers=_persist,
        )
        val_loader = DataLoader(
            val_ds,
            batch_size=batch_size,
            shuffle=False,
            num_workers=num_workers,
            pin_memory=pin_memory,
            persistent_workers=_persist,
        )
        test_loader = DataLoader(
            test_ds,
            batch_size=batch_size,
            shuffle=False,
            num_workers=num_workers,
            pin_memory=pin_memory,
            persistent_workers=_persist,
        )

        logger.info(
            "DataLoaderWrapper (Manifest): train=%d  val=%d  test=%d  "
            "batch=%d  workers=%d  pin_memory=%s",
            len(train_ds),
            len(val_ds),
            len(test_ds),
            batch_size,
            num_workers,
            pin_memory,
        )

        return train_loader, val_loader, test_loader

    @staticmethod
    def get_loaders(
        dataset: Dataset,
        batch_size: int = 32,
        num_workers: int = 2,
        pin_memory: bool = True,
        persistent_workers: bool = True,
    ) -> Tuple[DataLoader, DataLoader, DataLoader]:
        """
        Splits *dataset* into train / val / test and wraps each in a DataLoader.

        If *dataset* is a ``StaticSignDataset`` with a configured ``split_file``,
        manifest-based split loaders are generated automatically to guarantee zero leakage.

        Args:
            dataset:            A ``torch.utils.data.Dataset`` instance.
            batch_size:         Samples per batch.
            num_workers:        Parallel data-loading workers.
            pin_memory:         Pin memory to accelerate GPU transfer.
            persistent_workers: Keep worker processes alive between epochs.

        Returns:
            Tuple of ``(train_loader, val_loader, test_loader)``.
        """
        # If dataset is StaticSignDataset and has a valid split_file and no single split selected:
        if (
            isinstance(dataset, StaticSignDataset)
            and dataset.split_file is not None
            and dataset.split_file.exists()
            and dataset.split is None
        ):
            return DataLoaderWrapper.get_manifest_loaders(
                root_dir=dataset.root_dir,
                split_file=dataset.split_file,
                batch_size=batch_size,
                num_workers=num_workers,
                pin_memory=pin_memory,
                persistent_workers=persistent_workers,
                image_size=dataset.image_size,
            )

        # Attempt to read split ratios from config
        try:
            cfg = _get_dataset_config()
            dl_cfg = cfg.get("dataloader", {})
            train_ratio = float(dl_cfg.get("train_split", 0.8))
            val_ratio = float(dl_cfg.get("val_split", 0.1))
        except Exception:
            train_ratio, val_ratio = 0.8, 0.1

        n = len(dataset)

        if n == 0:
            logger.warning("DataLoaderWrapper: empty dataset received.")
            empty_loader = DataLoader(dataset, batch_size=batch_size)
            return empty_loader, empty_loader, empty_loader

        train_len = max(1, int(train_ratio * n))
        val_len = max(1, int(val_ratio * n))
        test_len = max(1, n - train_len - val_len)

        # Adjust for rounding
        if train_len + val_len + test_len > n:
            test_len = n - train_len - val_len

        train_ds, val_ds, test_ds = torch.utils.data.random_split(
            dataset, [train_len, val_len, test_len]
        )

        # persistent_workers requires num_workers > 0
        _persist = persistent_workers and num_workers > 0

        train_loader = DataLoader(
            train_ds,
            batch_size=batch_size,
            shuffle=True,
            num_workers=num_workers,
            pin_memory=pin_memory,
            persistent_workers=_persist,
        )
        val_loader = DataLoader(
            val_ds,
            batch_size=batch_size,
            shuffle=False,
            num_workers=num_workers,
            pin_memory=pin_memory,
            persistent_workers=_persist,
        )
        test_loader = DataLoader(
            test_ds,
            batch_size=batch_size,
            shuffle=False,
            num_workers=num_workers,
            pin_memory=pin_memory,
            persistent_workers=_persist,
        )

        logger.info(
            "DataLoaderWrapper: train=%d  val=%d  test=%d  "
            "batch=%d  workers=%d  pin_memory=%s",
            len(train_ds),
            len(val_ds),
            len(test_ds),
            batch_size,
            num_workers,
            pin_memory,
        )

        return train_loader, val_loader, test_loader


def load_dataset_by_name(
    dataset_name: str,
    image_size: Tuple[int, int],
    training: bool = True
) -> StaticSignDataset:
    """Loads a StaticSignDataset by configuration key (e.g. 'asl', 'isl_alphabet').

    Reads paths, split manifests, and class properties from configs/dataset.yaml.
    """
    cfg = _get_dataset_config()
    if dataset_name not in cfg:
        supported = [k for k, v in cfg.items() if isinstance(v, dict) and "path" in v]
        raise ValueError(
            f"Unknown dataset name '{dataset_name}'. "
            f"Supported configuration keys: {supported}"
        )

    ds_cfg = cfg[dataset_name]
    path_str = ds_cfg.get("path")
    if not path_str:
        raise ValueError(f"Dataset '{dataset_name}' config is missing 'path' property.")

    path = Path(path_str)
    if not path.exists():
        raise FileNotFoundError(
            f"Dataset directory for '{dataset_name}' not found at: {path}"
        )

    split_file = ds_cfg.get("split_file")
    if split_file:
        split_file = Path(split_file)
        if not split_file.is_absolute():
            split_file = CONFIG_DIR.parent / split_file

    classes = ds_cfg.get("classes")
    exclude_classes = ds_cfg.get("exclude_classes")

    return StaticSignDataset(
        root_dir=path,
        split_file=split_file,
        split=None,
        training=training,
        image_size=image_size,
        classes=classes,
        exclude_classes=exclude_classes,
    )
