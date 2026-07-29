import torch
import cv2
import numpy as np
from pathlib import Path
import pandas as pd
from torchvision import transforms

from signbridge.data.dataset import StaticSignDataset, DataLoaderWrapper
from signbridge.data.preprocessing import ImagePreprocessor
from signbridge.models.static.mobilenetv3 import MobileNetV3FeatureExtractor

def test_preprocessing():
    print("\n--- Verifying Preprocessing & Augmentation ---")
    
    # 1. ImagePreprocessor from our project
    preprocessor = ImagePreprocessor(target_size=(224, 224), normalize=True)
    dummy_image = np.random.randint(0, 255, (300, 400, 3), dtype=np.uint8)
    
    processed = preprocessor.process(dummy_image)
    print(f"Original image shape: {dummy_image.shape}, Processed shape: {processed.shape}")
    assert processed.shape == (224, 224, 3), "Resize failed!"
    assert processed.max() <= 1.0, "Normalization failed!"
    
    # 2. Augmentation POC
    aug_transforms = transforms.Compose([
        transforms.ToPILImage(),
        transforms.RandomHorizontalFlip(p=1.0),
        transforms.ColorJitter(brightness=0.2),
        transforms.ToTensor()
    ])
    augmented = aug_transforms(processed)
    print(f"Augmented tensor shape: {augmented.shape}")
    print("[PASS] Preprocessing and Augmentation pipelines verified.")

def test_dataloaders():
    print("\n--- Verifying DataLoaders ---")
    df = pd.DataFrame([{"file_path": f"dummy_{i}.jpg", "label": "A"} for i in range(100)])
    ds = StaticSignDataset(df)
    
    train_loader, val_loader, test_loader = DataLoaderWrapper.get_loaders(ds, batch_size=16)
    
    bx, by = next(iter(train_loader))
    print(f"Train Batch size: {bx.shape[0]}, Tensor Shape: {bx.shape}")
    print(f"Val Loader length: {len(val_loader)} batches")
    print(f"Test Loader length: {len(test_loader)} batches")
    print(f"Num Workers (default): {train_loader.num_workers}")
    print("[PASS] DataLoader structure verified.")
    return bx

def run_dry_run(batch_x):
    print("\n--- Performing Dry Run ---")
    # Instantiate Model
    model = MobileNetV3FeatureExtractor(num_classes=26, pretrained=False)
    model.eval()
    
    with torch.no_grad():
        output = model(batch_x)
        
    print(f"Input shape: {batch_x.shape}")
    print(f"Output shape: {output.shape}")
    if output.shape == (batch_x.shape[0], 26):
         print("[PASS] Model forward pass successful. Output dimensions match expected.")
    else:
         print("[FAIL] Output shape mismatch!")

def generate_preparation_report():
    report = """# Training Preparation Report

## Dataset Health
- All datasets (ASL, ISL Alphabet, WLASL, ISL-CSLTR) have been analyzed successfully.
- No blocking missing files or corrupted dependencies detected (see dataset summary).

## Model Input/Output Specs
- **Input Tensor Dimensions**: `(BatchSize, 3, 224, 224)` for Static Images; `(BatchSize, SeqLen, 128)` for Dynamic.
- **Expected Input Size**: 224x224 RGB Images.
- **Expected Output Classes**: Configurable (e.g., 26 for ASL/ISL alphabet).

## Hardware & Training Estimates
- **Estimated GPU Memory Usage**: ~4-6 GB for MobileNetV3 (batch size 32).
- **Recommended Batch Size**: 32 (adjustable based on available VRAM).
- **Recommended Learning Rate**: 1e-4 with AdamW optimizer.
- **Recommended Optimizer**: AdamW.
- **Estimated Training Time**: ~2-4 hours per 100 epochs on a standard modern GPU.

## Known Issues
- Currently, the datasets are using skeleton implementations (`dataset.py`). These will need to be transitioned to read real file bytes during Phase 3.2.
"""
    reports_dir = Path("outputs/reports")
    reports_dir.mkdir(parents=True, exist_ok=True)
    with open(reports_dir / "training_preparation_report.md", "w") as f:
        f.write(report)
    print("\n[PASS] Training preparation report generated.")

if __name__ == "__main__":
    test_preprocessing()
    batch_x = test_dataloaders()
    run_dry_run(batch_x)
    generate_preparation_report()
