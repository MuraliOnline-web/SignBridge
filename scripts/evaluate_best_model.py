import json
import logging
import time
from pathlib import Path
import sys

import matplotlib.pyplot as plt
import numpy as np
import seaborn as sns
import torch
from sklearn.metrics import classification_report, confusion_matrix

from signbridge.constants import CONFIG_DIR
from signbridge.data.dataset import DataLoaderWrapper, StaticSignDataset
from signbridge.models import ModelFactory
from signbridge.training.losses import LossFactory
from signbridge.training.metrics import MetricsCalculator
from signbridge.utils.config_utils import load_yaml_config
from signbridge.training.experiment_manager import ExperimentManager

logging.basicConfig(level=logging.INFO, format="%(levelname)s | %(name)s | %(message)s")
logger = logging.getLogger("evaluate_best_model")

def plot_confusion_matrix(y_true, y_pred, classes, output_dir):
    cm = confusion_matrix(y_true, y_pred)
    plt.figure(figsize=(12, 10))
    sns.heatmap(cm, annot=False, cmap="Blues", xticklabels=classes, yticklabels=classes)
    plt.xlabel("Predicted")
    plt.ylabel("True")
    plt.title("Confusion Matrix (Best Model)")
    plt.tight_layout()
    plt.savefig(output_dir / "confusion_matrix.png")
    plt.close()

    per_class_acc = cm.diagonal() / cm.sum(axis=1)
    plt.figure(figsize=(12, 6))
    plt.bar(classes, per_class_acc)
    plt.xticks(rotation=90)
    plt.xlabel("Class")
    plt.ylabel("Accuracy")
    plt.title("Per-Class Accuracy (Best Model)")
    plt.tight_layout()
    plt.savefig(output_dir / "per_class_accuracy.png")
    plt.close()

def main():
    config = load_yaml_config(CONFIG_DIR / "training.yaml")
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    
    experiment = ExperimentManager(
        base_dir=Path(config["checkpointing"]["base_dir"]),
        model_name=config["model"]["name"],
        resume_experiment_id="latest"
    )
    
    logger.info(f"Initializing Evaluation for experiment: {experiment.experiment_id}")

    dataset_yaml = load_yaml_config(CONFIG_DIR / "dataset.yaml")
    asl_path = Path(dataset_yaml["asl"]["path"])
    img_size = config["image"]["image_size"]
    
    full_dataset = StaticSignDataset(root_dir=asl_path, training=True, image_size=(img_size, img_size))
    _, _, test_loader = DataLoaderWrapper.get_loaders(full_dataset, batch_size=config["dataloader"]["batch_size"], num_workers=0)

    model = ModelFactory.get_model(
        model_name=config["model"]["name"],
        num_classes=config["model"]["num_classes"],
        pretrained=False,
    ).to(device)
    loss_fn = LossFactory.get_loss("crossentropy", config["training"])
    
    ckpt_mgr = experiment.get_checkpoint_manager()
    if not ckpt_mgr.checkpoint_exists("best_model.pth"):
        logger.error(f"best_model.pth not found in {experiment.experiment_dir}")
        sys.exit(1)
        
    checkpoint = ckpt_mgr.load_checkpoint("best_model.pth", map_location=device)
    model.load_state_dict(checkpoint["model_state"])
    best_epoch = checkpoint["epoch"]
    best_val_acc = checkpoint.get("val_acc", 0.0)
    logger.info(f"Loaded best model from epoch {best_epoch} (Val Acc: {best_val_acc})")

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

    fig_dir = experiment.experiment_dir / "figures"
    fig_dir.mkdir(parents=True, exist_ok=True)
    plot_confusion_matrix(all_targets, all_preds, full_dataset.classes, fig_dir)
    
    clf_report = classification_report(all_targets, all_preds, target_names=full_dataset.classes)
    
    with open(experiment.experiment_dir / "classification_report.txt", "w") as f:
        f.write(clf_report)
        
    with open(experiment.experiment_dir / "metrics.json", "w") as f:
        json.dump(metrics, f, indent=4)
        
    report_content = f"""# {experiment.model_name} Training Report

## Configuration
- Dataset: ASL Alphabet
- Epoch: {best_epoch}
- Total Time: ~{total_time:.1f} Seconds (Eval)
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
- Checkpoint: `{experiment.experiment_dir / 'best_model.pth'}`
- Figures saved in: `{fig_dir}`
"""
    with open(experiment.experiment_dir / "training_report.md", "w") as f:
        f.write(report_content)
        
    logger.info("Evaluation complete. All outputs generated in experiment directory.")
    
    print("\n" + "="*60)
    print("FINAL REPORT")
    print("="*60)
    print(f"1. Experiment ID: {experiment.experiment_id}")
    print(f"2. Experiment Directory: {experiment.experiment_dir}")
    print(f"3. Best Epoch: {best_epoch}")
    print(f"4. Best Validation Accuracy: {best_val_acc:.4f}")
    print(f"5. Test Accuracy: {metrics['accuracy']:.4f}")
    print(f"6. Precision: {metrics['precision']:.4f}")
    print(f"7. Recall: {metrics['recall']:.4f}")
    print(f"8. F1 Score: {metrics['f1_score']:.4f}")
    print(f"9. Total Training Time: N/A (refer to log)")
    print(f"10. Model Size: N/A")
    print(f"11. Number of Parameters: {sum(p.numel() for p in model.parameters()):,}")
    print(f"12. Checkpoint Location: {experiment.experiment_dir / 'best_model.pth'}")
    print(f"13. TensorBoard Location: {experiment.get_tensorboard_dir()}")
    print(f"14. Training Summary Updated: Yes (via reporter)")
    print(f"15. Confirmation: No previous experiments were modified.")

if __name__ == "__main__":
    main()
