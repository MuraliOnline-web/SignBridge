"""
train_static.py

Executes the static model training pipeline for SignBridge.
Fully compatible with configs/training.yaml.
Handles training, validation, checkpointing, and evaluation.
"""

from __future__ import annotations

import csv
import json
import logging
import random
import time
from pathlib import Path
from typing import Any, Dict

import matplotlib.pyplot as plt
import numpy as np
import seaborn as sns
import torch
from sklearn.metrics import classification_report, confusion_matrix
from torch.utils.tensorboard import SummaryWriter

from signbridge.constants import CONFIG_DIR
from signbridge.data.dataset import DataLoaderWrapper, StaticSignDataset
from signbridge.logger import setup_logger
from signbridge.models.static.mobilenetv3 import MobileNetV3FeatureExtractor
from signbridge.training.callbacks import CheckpointManager, EarlyStopping
from signbridge.training.losses import LossFactory
from signbridge.training.metrics import MetricsCalculator
from signbridge.training.optimizer import OptimizerFactory
from signbridge.training.scheduler import SchedulerFactory
from signbridge.utils.config_utils import load_yaml_config

logger = setup_logger(__name__)


def set_seed(seed: int, deterministic: bool = True) -> None:
    """Set random seed for reproducibility."""
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)
    if deterministic:
        torch.use_deterministic_algorithms(True, warn_only=True)


def plot_curves(history: list[dict], output_dir: Path) -> None:
    """Generate and save training curves."""
    output_dir.mkdir(parents=True, exist_ok=True)
    
    epochs = [x["epoch"] for x in history]
    train_loss = [x["train_loss"] for x in history]
    val_loss = [x["val_loss"] for x in history]
    train_acc = [x["train_acc"] for x in history]
    val_acc = [x["val_acc"] for x in history]
    lr = [x["learning_rate"] for x in history]

    # Loss Curve
    plt.figure()
    plt.plot(epochs, train_loss, label="Train Loss")
    plt.plot(epochs, val_loss, label="Val Loss")
    plt.xlabel("Epoch")
    plt.ylabel("Loss")
    plt.title("Training and Validation Loss")
    plt.legend()
    plt.savefig(output_dir / "loss_curve.png")
    plt.close()

    # Accuracy Curve
    plt.figure()
    plt.plot(epochs, train_acc, label="Train Acc")
    plt.plot(epochs, val_acc, label="Val Acc")
    plt.xlabel("Epoch")
    plt.ylabel("Accuracy")
    plt.title("Training and Validation Accuracy")
    plt.legend()
    plt.savefig(output_dir / "accuracy_curve.png")
    plt.close()

    # Learning Rate Curve
    plt.figure()
    plt.plot(epochs, lr, label="Learning Rate", color='g')
    plt.xlabel("Epoch")
    plt.ylabel("Learning Rate")
    plt.title("Learning Rate Schedule")
    plt.legend()
    plt.savefig(output_dir / "lr_curve.png")
    plt.close()


def plot_confusion_matrix(y_true: np.ndarray, y_pred: np.ndarray, classes: list[str], output_dir: Path) -> None:
    """Generate and save confusion matrix."""
    cm = confusion_matrix(y_true, y_pred)
    plt.figure(figsize=(12, 10))
    sns.heatmap(cm, annot=False, cmap="Blues", xticklabels=classes, yticklabels=classes)
    plt.xlabel("Predicted")
    plt.ylabel("True")
    plt.title("Confusion Matrix")
    plt.tight_layout()
    plt.savefig(output_dir / "confusion_matrix.png")
    plt.close()

    # Per-class accuracy
    per_class_acc = cm.diagonal() / cm.sum(axis=1)
    plt.figure(figsize=(12, 6))
    plt.bar(classes, per_class_acc)
    plt.xticks(rotation=90)
    plt.xlabel("Class")
    plt.ylabel("Accuracy")
    plt.title("Per-Class Accuracy")
    plt.tight_layout()
    plt.savefig(output_dir / "per_class_accuracy.png")
    plt.close()


def evaluate_model(model: torch.nn.Module, data_loader: torch.utils.data.DataLoader, device: torch.device, loss_fn: torch.nn.Module) -> dict:
    """Evaluate the model on a dataloader."""
    model.eval()
    total_loss = 0.0
    all_preds = []
    all_targets = []

    with torch.no_grad():
        for x, y in data_loader:
            x, y = x.to(device), y.to(device)
            logits = model(x)
            loss = loss_fn(logits, y)
            total_loss += loss.item()
            
            preds = torch.argmax(logits, dim=1)
            all_preds.extend(preds.cpu().numpy())
            all_targets.extend(y.cpu().numpy())

    avg_loss = total_loss / len(data_loader)
    metrics = MetricsCalculator.calculate(np.array(all_targets), np.array(all_preds))
    metrics["loss"] = avg_loss
    return metrics, np.array(all_targets), np.array(all_preds)


def run_training_static(config: dict) -> None:
    """Execute the full static training pipeline."""
    logger.info("Initializing Static Model Training Pipeline...")

    # Configuration parsing
    gen_cfg = config.get("general", {})
    train_cfg = config.get("training", {})
    dl_cfg = config.get("dataloader", {})
    img_cfg = config.get("image", {})
    log_cfg = config.get("logging", {})
    ckpt_cfg = config.get("checkpoint", {})

    # Seed
    set_seed(gen_cfg.get("random_seed", 42), gen_cfg.get("deterministic", True))

    # Device
    device_cfg = gen_cfg.get("device", "auto")
    if device_cfg == "auto":
        if torch.cuda.is_available():
            device = torch.device("cuda")
        elif hasattr(torch.backends, "mps") and torch.backends.mps.is_available():
            device = torch.device("mps")
        else:
            device = torch.device("cpu")
    else:
        device = torch.device(device_cfg)
    logger.info(f"Using device: {device}")

    # Dataset & DataLoader
    dataset_yaml = load_yaml_config(CONFIG_DIR / "dataset.yaml")
    asl_path = Path(dataset_yaml["asl"]["path"])
    
    img_size = img_cfg.get("image_size", 224)
    logger.info(f"Loading ASL dataset from {asl_path}...")
    
    full_dataset = StaticSignDataset(
        root_dir=asl_path,
        training=True,
        image_size=(img_size, img_size)
    )
    
    train_loader, val_loader, test_loader = DataLoaderWrapper.get_loaders(
        full_dataset,
        batch_size=dl_cfg.get("batch_size", 32),
        num_workers=dl_cfg.get("num_workers", 4),
        pin_memory=dl_cfg.get("pin_memory", False),
        persistent_workers=dl_cfg.get("persistent_workers", True)
    )

    # Model
    model = MobileNetV3FeatureExtractor(
        num_classes=config.get("model", {}).get("num_classes", 29),
        pretrained=config.get("model", {}).get("pretrained", True)
    ).to(device)
    
    # Optimizer, Loss, Scheduler
    optimizer = OptimizerFactory.get_optimizer(model.parameters(), train_cfg)
    loss_fn = LossFactory.get_loss("crossentropy", train_cfg)
    scheduler = SchedulerFactory.get_scheduler(optimizer, config.get("scheduler", {}))
    
    # Callbacks
    early_stopping = EarlyStopping(
        patience=train_cfg.get("early_stopping_patience", 5)
    )
    checkpoint_dir = Path(ckpt_cfg.get("checkpoint_dir", "saved_models/static/mobilenetv3"))
    checkpoint_manager = CheckpointManager(checkpoint_dir)
    
    # Logging
    tb_dir = Path(log_cfg.get("tensorboard_dir", "logs/tensorboard/mobilenetv3_asl"))
    tb_dir.mkdir(parents=True, exist_ok=True)
    writer = SummaryWriter(log_dir=str(tb_dir))
    
    history_file = Path(log_cfg.get("history_file", "outputs/reports/training_history.csv"))
    history_file.parent.mkdir(parents=True, exist_ok=True)
    history = []
    
    # AMP
    use_amp = gen_cfg.get("mixed_precision", False) and device.type == "cuda"
    scaler = torch.cuda.amp.GradScaler(enabled=use_amp)

    epochs = train_cfg.get("epochs", 25)
    clip_val = train_cfg.get("gradient_clipping", 1.0)
    
    start_epoch = 1
    best_val_acc = 0.0
    best_epoch = 0

    last_model_path = checkpoint_dir / "last_model.pth"
    if last_model_path.exists():
        logger.info(f"Found checkpoint at {last_model_path}. Resuming training...")
        checkpoint = torch.load(last_model_path, map_location=device)
        model.load_state_dict(checkpoint["model_state"])
        optimizer.load_state_dict(checkpoint["optimizer_state"])
        scheduler.load_state_dict(checkpoint["scheduler_state"])
        start_epoch = checkpoint["epoch"] + 1
        best_val_acc = checkpoint.get("val_acc", 0.0)
        best_epoch = checkpoint.get("best_epoch", checkpoint["epoch"])
        logger.info(f"Resumed from epoch {checkpoint['epoch']} with best_val_acc={best_val_acc:.4f}")
    
    logger.info(f"Starting training for {epochs} epochs...")
    start_time = time.time()

    for epoch in range(start_epoch, epochs + 1):
        epoch_start = time.time()
        
        # Training Phase
        model.train()
        train_loss = 0.0
        train_preds, train_targets = [], []
        
        for batch_idx, (x, y) in enumerate(train_loader):
            x, y = x.to(device), y.to(device)
            
            optimizer.zero_grad()
            
            with torch.cuda.amp.autocast(enabled=use_amp):
                logits = model(x)
                loss = loss_fn(logits, y)
                
            scaler.scale(loss).backward()
            
            if clip_val > 0.0:
                scaler.unscale_(optimizer)
                torch.nn.utils.clip_grad_norm_(model.parameters(), clip_val)
                
            scaler.step(optimizer)
            scaler.update()
            
            train_loss += loss.item()
            preds = torch.argmax(logits, dim=1)
            train_preds.extend(preds.cpu().numpy())
            train_targets.extend(y.cpu().numpy())
            
        train_metrics = MetricsCalculator.calculate(np.array(train_targets), np.array(train_preds))
        avg_train_loss = train_loss / len(train_loader)
        
        # Validation Phase
        val_metrics, _, _ = evaluate_model(model, val_loader, device, loss_fn)
        
        # Scheduler step
        if isinstance(scheduler, torch.optim.lr_scheduler.ReduceLROnPlateau):
            scheduler.step(val_metrics["loss"])
        else:
            scheduler.step()
            
        current_lr = optimizer.param_groups[0]['lr']
        epoch_dur = time.time() - epoch_start
        
        logger.info(f"Epoch {epoch:03d}/{epochs:03d} | "
                    f"Train Loss: {avg_train_loss:.4f} Acc: {train_metrics['accuracy']:.4f} | "
                    f"Val Loss: {val_metrics['loss']:.4f} Acc: {val_metrics['accuracy']:.4f} | "
                    f"LR: {current_lr:.6f} | Time: {epoch_dur:.1f}s")
                    
        # Tensorboard
        writer.add_scalar("Loss/train", avg_train_loss, epoch)
        writer.add_scalar("Loss/val", val_metrics["loss"], epoch)
        writer.add_scalar("Accuracy/train", train_metrics["accuracy"], epoch)
        writer.add_scalar("Accuracy/val", val_metrics["accuracy"], epoch)
        writer.add_scalar("Learning_Rate", current_lr, epoch)
        
        # History
        epoch_data = {
            "epoch": epoch,
            "train_loss": avg_train_loss,
            "train_acc": train_metrics["accuracy"],
            "val_loss": val_metrics["loss"],
            "val_acc": val_metrics["accuracy"],
            "learning_rate": current_lr,
            "time": epoch_dur
        }
        history.append(epoch_data)
        
        # Checkpointing
        state = {
            "epoch": epoch,
            "model_state": model.state_dict(),
            "optimizer_state": optimizer.state_dict(),
            "scheduler_state": scheduler.state_dict(),
            "val_acc": val_metrics["accuracy"]
        }
        
        if ckpt_cfg.get("save_last", True):
            checkpoint_manager.save_checkpoint(state, "last_model.pth")
            
        if val_metrics["accuracy"] > best_val_acc:
            best_val_acc = val_metrics["accuracy"]
            best_epoch = epoch
            if ckpt_cfg.get("save_best_only", True):
                checkpoint_manager.save_checkpoint(state, "best_model.pth")
                
        freq = ckpt_cfg.get("checkpoint_frequency", 5)
        if freq > 0 and epoch % freq == 0:
            checkpoint_manager.save_checkpoint(state, f"checkpoint_ep{epoch}.pth")
            
        # Early stopping
        early_stopping(val_metrics["loss"])
        if early_stopping.early_stop:
            logger.info(f"Early stopping triggered at epoch {epoch}")
            break
            
    writer.close()
    
    # Save History CSV
    if log_cfg.get("save_training_history", True):
        with open(history_file, mode="w", newline="") as f:
            writer_csv = csv.DictWriter(f, fieldnames=history[0].keys())
            writer_csv.writeheader()
            writer_csv.writerows(history)
            
    # Plotting
    fig_dir = Path("outputs/figures")
    plot_curves(history, fig_dir)
    
    # -----------------------------------------------------------------
    # Final Evaluation on Test Set
    # -----------------------------------------------------------------
    logger.info("Evaluating Best Model on Test Set...")
    best_model_path = checkpoint_dir / "best_model.pth"
    if best_model_path.exists():
        checkpoint = torch.load(best_model_path, map_location=device)
        model.load_state_dict(checkpoint["model_state"])
        logger.info(f"Loaded best model from epoch {checkpoint['epoch']}")
    
    test_metrics, test_targets, test_preds = evaluate_model(model, test_loader, device, loss_fn)
    
    classes = full_dataset.classes
    plot_confusion_matrix(test_targets, test_preds, classes, fig_dir)
    
    clf_report = classification_report(test_targets, test_preds, target_names=classes)
    
    with open("outputs/reports/classification_report.txt", "w") as f:
        f.write(clf_report)
        
    with open("outputs/reports/metrics.json", "w") as f:
        json.dump(test_metrics, f, indent=4)
        
    total_time = time.time() - start_time
    
    # Generate Training Report
    report_content = f"""# MobileNetV3 Training Report

## Configuration
- Dataset: ASL Alphabet
- Epochs completed: {epoch}
- Best Epoch: {best_epoch}
- Total Time: {total_time:.2f} seconds
- Hardware: {device}

## Performance
- Best Validation Accuracy: {best_val_acc:.4f}
- Test Loss: {test_metrics['loss']:.4f}
- Test Accuracy: {test_metrics['accuracy']:.4f}
- Test Precision: {test_metrics['precision']:.4f}
- Test Recall: {test_metrics['recall']:.4f}
- Test F1 Score: {test_metrics['f1_score']:.4f}

## Model Summary
- Total Parameters: {sum(p.numel() for p in model.parameters()):,}
- Trainable Parameters: {sum(p.numel() for p in model.parameters() if p.requires_grad):,}

## Checkpoints & Logs
- Best Checkpoint: `{checkpoint_dir / "best_model.pth"}`
- TensorBoard Logs: `{tb_dir}`
- Figures saved in: `{fig_dir}`
"""
    with open("outputs/reports/training_report.md", "w") as f:
        f.write(report_content)
        
    logger.info("Training and Evaluation complete. All outputs generated.")
