import json
import logging
import time
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import seaborn as sns
import torch
from sklearn.metrics import classification_report, confusion_matrix

from signbridge.constants import CONFIG_DIR
from signbridge.data.dataset import DataLoaderWrapper, StaticSignDataset
from signbridge.models.static.mobilenetv3 import MobileNetV3FeatureExtractor
from signbridge.training.losses import LossFactory
from signbridge.training.metrics import MetricsCalculator
from signbridge.utils.config_utils import load_yaml_config

logging.basicConfig(level=logging.INFO, format="%(levelname)s | %(name)s | %(message)s")
logger = logging.getLogger("evaluate_last_model")

def plot_confusion_matrix(y_true, y_pred, classes, output_dir):
    cm = confusion_matrix(y_true, y_pred)
    plt.figure(figsize=(12, 10))
    sns.heatmap(cm, annot=False, cmap="Blues", xticklabels=classes, yticklabels=classes)
    plt.xlabel("Predicted")
    plt.ylabel("True")
    plt.title("Confusion Matrix (Last Model)")
    plt.tight_layout()
    plt.savefig(output_dir / "last_model_confusion_matrix.png")
    plt.close()

    per_class_acc = cm.diagonal() / cm.sum(axis=1)
    plt.figure(figsize=(12, 6))
    plt.bar(classes, per_class_acc)
    plt.xticks(rotation=90)
    plt.xlabel("Class")
    plt.ylabel("Accuracy")
    plt.title("Per-Class Accuracy (Last Model)")
    plt.tight_layout()
    plt.savefig(output_dir / "last_model_per_class_accuracy.png")
    plt.close()

def main():
    config = load_yaml_config(CONFIG_DIR / "training.yaml")
    gen_cfg = config.get("general", {})
    dl_cfg = config.get("dataloader", {})
    img_cfg = config.get("image", {})
    train_cfg = config.get("training", {})
    
    device = torch.device("cpu")
    logger.info("Initializing Evaluation for last_model...")

    dataset_yaml = load_yaml_config(CONFIG_DIR / "dataset.yaml")
    asl_path = Path(dataset_yaml["asl"]["path"])
    img_size = img_cfg.get("image_size", 224)
    
    full_dataset = StaticSignDataset(root_dir=asl_path, training=True, image_size=(img_size, img_size))
    _, _, test_loader = DataLoaderWrapper.get_loaders(full_dataset, batch_size=32, num_workers=0)

    model = MobileNetV3FeatureExtractor(num_classes=config.get("model", {}).get("num_classes", 29), pretrained=True).to(device)
    loss_fn = LossFactory.get_loss("crossentropy", train_cfg)
    
    last_model_path = Path("saved_models/mobilenetv3_asl/last_model.pth")
    checkpoint = torch.load(last_model_path, map_location=device)
    model.load_state_dict(checkpoint["model_state"])
    best_epoch = checkpoint["epoch"]
    best_val_acc = checkpoint.get("val_acc", 0.0)
    logger.info(f"Loaded last model from epoch {best_epoch} (Val Acc: {best_val_acc})")

    model.eval()
    total_loss = 0.0
    all_preds, all_targets = [], []

    logger.info("Evaluating on test set...")
    start_time = time.time()
    with torch.no_grad():
        for x, y in test_loader:
            x, y = x.to(device), y.to(device)
            logits = model(x)
            loss = loss_fn(logits, y)
            total_loss += loss.item()
            preds = torch.argmax(logits, dim=1)
            all_preds.extend(preds.cpu().numpy())
            all_targets.extend(y.cpu().numpy())

    avg_loss = total_loss / len(test_loader)
    metrics = MetricsCalculator.calculate(np.array(all_targets), np.array(all_preds))
    metrics["loss"] = avg_loss
    total_time = time.time() - start_time

    fig_dir = Path("outputs/figures")
    plot_confusion_matrix(all_targets, all_preds, full_dataset.classes, fig_dir)
    
    clf_report = classification_report(all_targets, all_preds, target_names=full_dataset.classes)
    
    reports_dir = Path("outputs/reports")
    reports_dir.mkdir(parents=True, exist_ok=True)
    with open(reports_dir / "last_model_classification_report.txt", "w") as f:
        f.write(clf_report)
        
    with open(reports_dir / "last_model_metrics.json", "w") as f:
        json.dump(metrics, f, indent=4)
        
    report_content = f"""# MobileNetV3 Training Report (Last Model)

## Configuration
- Dataset: ASL Alphabet
- Epoch: {best_epoch}
- Total Time: ~14 Hours (CPU)
- Hardware: {device}

## Performance
- Validation Accuracy: {best_val_acc:.4f}
- Test Loss: {metrics['loss']:.4f}
- Test Accuracy: {metrics['accuracy']:.4f}
- Test Precision: {metrics['precision']:.4f}
- Test Recall: {metrics['recall']:.4f}
- Test F1 Score: {metrics['f1_score']:.4f}

## Model Summary
- Total Parameters: {sum(p.numel() for p in model.parameters()):,}
- Trainable Parameters: {sum(p.numel() for p in model.parameters() if p.requires_grad):,}

## Checkpoints & Logs
- Checkpoint: `{last_model_path}`
- Figures saved in: `{fig_dir}`
"""
    with open(reports_dir / "last_model_training_report.md", "w") as f:
        f.write(report_content)
        
    logger.info("Evaluation complete. All outputs generated.")

if __name__ == "__main__":
    main()
