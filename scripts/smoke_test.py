import torch
import pandas as pd
from signbridge.data.dataset import StaticSignDataset, DataLoaderWrapper
from signbridge.models.static.mobilenetv3 import MobileNetV3FeatureExtractor

def run_smoke_test():
    print("=== Smoke Test Execution ===")
    print("[1] Creating dummy dataset...")
    df = pd.DataFrame([{"file_path": "dummy.jpg", "label": "A"}] * 5)
    ds = StaticSignDataset(df)
    
    print("[2] Creating DataLoaders...")
    train_loader, _, _ = DataLoaderWrapper.get_loaders(ds, batch_size=2)
    
    batch_x, batch_y = next(iter(train_loader))
    print(f"Batch X shape: {batch_x.shape}, Batch Y shape: {batch_y.shape}")
    
    print("[3] Passing batch through MobileNetV3...")
    model = MobileNetV3FeatureExtractor(num_classes=26, pretrained=False)
    output = model(batch_x)
    print(f"Output shape: {output.shape}")
    
    if output.shape == (2, 26):
        print("\n\033[92m[PASS]\033[0m Smoke test completed successfully!")
    else:
        print("\n\033[91m[FAIL]\033[0m Unexpected tensor shapes.")

if __name__ == "__main__":
    run_smoke_test()
