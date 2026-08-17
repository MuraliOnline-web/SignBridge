import time
import json
import csv
from pathlib import Path
from datetime import datetime
import torch
import torch.nn as nn
from torch.utils.data import DataLoader
from torch.utils.tensorboard import SummaryWriter
import numpy as np
from tqdm import tqdm
from sklearn.metrics import classification_report
import os

from signbridge.logger import setup_logger
from signbridge.training.callbacks import EarlyStopping
from signbridge.training.experiment_manager import ExperimentManager
from signbridge.training.metrics import MetricsCalculator
from signbridge.evaluation.metrics import plot_confusion_matrix, plot_curves
from signbridge.evaluation.reporter import TrainingReporter

logger = setup_logger(__name__)

def count_parameters(model):
    total = sum(p.numel() for p in model.parameters())
    trainable = sum(p.numel() for p in model.parameters() if p.requires_grad)
    return total, trainable

def run_training_static(
    model: nn.Module, 
    train_loader: DataLoader, 
    val_loader: DataLoader, 
    test_loader: DataLoader, 
    optimizer: torch.optim.Optimizer, 
    scheduler, 
    loss_fn: nn.Module, 
    device: torch.device, 
    config: dict, 
    dataset_name: str,
    model_name: str,
    classes: list
):
    """Executes the interactive static training loop with live terminal monitoring.
    
    Uses the ExperimentManager to create a unique experiment directory for
    every training run, preventing checkpoint collisions between runs.
    """
    
    # ---------------------------------------------------------
    # Configuration Setup
    # ---------------------------------------------------------
    from signbridge.evaluation.evaluator import evaluate_model

    train_cfg = config.get("training", {})
    ckpt_cfg = config.get("checkpointing", {})
    log_cfg = config.get("logging", {})
    gen_cfg = config.get("general", {})
    
    epochs = train_cfg.get("epochs", 35)
    clip_val = train_cfg.get("gradient_clipping", 1.0)
    batch_size = train_loader.batch_size
    
    early_stopping = EarlyStopping(
        patience=train_cfg.get("early_stopping_patience", 5),
        min_delta=train_cfg.get("min_delta", 0.0)
    )
    
    # ---------------------------------------------------------
    # Experiment Manager — Unique Run Directory
    # ---------------------------------------------------------
    base_dir = Path(ckpt_cfg.get("base_dir", "saved_models/static"))
    resume_id = ckpt_cfg.get("resume_experiment_id", None)
    
    experiment = ExperimentManager(
        base_dir=base_dir,
        model_name=model_name,
        resume_experiment_id=resume_id,
    )
    
    checkpoint_manager = experiment.get_checkpoint_manager()
    
    # Save a frozen copy of the training config for reproducibility
    experiment.save_config_snapshot(config)
    
    # TensorBoard — scoped inside the experiment directory
    tb_dir = experiment.get_tensorboard_dir()
    writer = SummaryWriter(log_dir=str(tb_dir))
    
    use_amp = gen_cfg.get("mixed_precision", False) and device.type == "cuda"
    scaler = torch.cuda.amp.GradScaler(enabled=use_amp)
    
    total_params, trainable_params = count_parameters(model)
    model_size_mb = total_params * 4 / (1024 ** 2)

    # ---------------------------------------------------------
    # Resume Checkpoint Logic (scoped to experiment directory)
    # ---------------------------------------------------------
    start_epoch = 1
    best_val_acc = 0.0
    best_epoch = 0

    print("\n" + "-"*60)
    print("TRAINING HEADER")
    print("-"*60)
    print(f"Model: {model_name}")
    print(f"Dataset: {dataset_name}")
    print(f"Experiment ID: {experiment.experiment_id}")
    print(f"Experiment Dir: {experiment.experiment_dir}")
    print(f"Number of Classes: {len(classes)}")
    print(f"Epochs: {epochs}")
    print(f"Batch Size: {batch_size}")
    print(f"Optimizer: {type(optimizer).__name__}")
    print(f"Scheduler: {type(scheduler).__name__}")
    print(f"Loss Function: {type(loss_fn).__name__}")
    print(f"Device: {device}")
    print(f"Train Samples: {len(train_loader.dataset)}")
    print(f"Validation Samples: {len(val_loader.dataset)}")
    print(f"Test Samples: {len(test_loader.dataset)}")
    print(f"Total Parameters: {total_params:,}")
    print(f"Trainable Parameters: {trainable_params:,}")
    print("-" * 60 + "\n")

    # Resume only from last_model.pth WITHIN this experiment directory
    if checkpoint_manager.checkpoint_exists("last_model.pth"):
        print(f"Loading checkpoint from experiment '{experiment.experiment_id}'...")
        checkpoint = checkpoint_manager.load_checkpoint("last_model.pth", map_location=device)
        experiment.validate_checkpoint_safety(checkpoint)
        model.load_state_dict(checkpoint["model_state"])
        optimizer.load_state_dict(checkpoint["optimizer_state"])
        scheduler.load_state_dict(checkpoint["scheduler_state"])
        start_epoch = checkpoint["epoch"] + 1
        best_val_acc = checkpoint.get("val_acc", 0.0)
        best_epoch = checkpoint.get("best_epoch", checkpoint["epoch"])
        print(f"Resuming from Epoch {checkpoint['epoch']} with best_val_acc={best_val_acc:.4f}\n")

    print("Starting Training...")
    start_time = time.time()
    history = []

    # ---------------------------------------------------------
    # Training Loop
    # ---------------------------------------------------------
    for epoch in range(start_epoch, epochs + 1):
        epoch_start = time.time()
        
        # Train
        model.train()
        train_loss = 0.0
        correct = 0
        total = 0
        
        print(f"\nEpoch {epoch}/{epochs}")
        print("Train:")
        
        # Interactive tqdm progress bar
        pbar = tqdm(train_loader, total=len(train_loader), desc="Batch Progress", unit="batch", 
                    bar_format="{desc}: {percentage:3.0f}%|{bar}| {n_fmt}/{total_fmt} batches [Elapsed: {elapsed} < ETA: {remaining}, Speed: {rate_fmt}]")
        
        for batch_idx, (x, y) in enumerate(pbar):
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
            
            batch_loss = loss.item()
            train_loss += batch_loss
            
            preds = torch.argmax(logits, dim=1)
            correct += (preds == y).sum().item()
            total += y.size(0)
            
            run_loss = train_loss / (batch_idx + 1)
            run_acc = (correct / total) * 100
            
            # Live Metrics
            pbar.set_postfix({
                "Batch Loss": f"{batch_loss:.4f}",
                "Running Loss": f"{run_loss:.4f}",
                "Running Accuracy": f"{run_acc:.2f}%"
            })
            
        avg_train_loss = train_loss / len(train_loader)
        train_acc = correct / total
        
        print("Evaluating...")
        val_metrics, _, _ = evaluate_model(model, val_loader, device, loss_fn)
        
        # Scheduler
        old_lr = optimizer.param_groups[0]['lr']
        if isinstance(scheduler, torch.optim.lr_scheduler.ReduceLROnPlateau):
            scheduler.step(val_metrics["loss"])
        else:
            scheduler.step()
        new_lr = optimizer.param_groups[0]['lr']
        
        epoch_dur = time.time() - epoch_start
        total_elapsed = time.time() - start_time
        avg_epoch_time = total_elapsed / (epoch - start_epoch + 1)
        eta_secs = avg_epoch_time * (epochs - epoch)
        
        print("\n" + "-"*60)
        print(f"Epoch {epoch}/{epochs} Completed")
        print(f"Training Loss:         {avg_train_loss:.4f}")
        print(f"Training Accuracy:     {train_acc * 100:.2f}%")
        print(f"Validation Loss:       {val_metrics['loss']:.4f}")
        print(f"Validation Accuracy:   {val_metrics['accuracy'] * 100:.2f}%")
        print(f"Learning Rate:         {new_lr:.6f}")
        print(f"Epoch Time:            {epoch_dur:.1f}s")
        print(f"Total Elapsed Time:    {total_elapsed/60:.1f}m")
        print(f"Estimated Remaining:   {eta_secs/60:.1f}m")
        
        if new_lr < old_lr:
            print(f"\nLearning Rate Reduced")
            print(f"Old LR: {old_lr:.6f} | New LR: {new_lr:.6f}")

        # Checkpointing
        state = {
            "epoch": epoch,
            "model_name": model_name,
            "dataset_name": dataset_name,
            "model_state": model.state_dict(),
            "optimizer_state": optimizer.state_dict(),
            "scheduler_state": scheduler.state_dict(),
            "val_acc": val_metrics["accuracy"],
            "best_epoch": best_epoch,
            "experiment_id": experiment.experiment_id,
        }
        
        print("\n✓ Saving checkpoint...")
        if ckpt_cfg.get("save_last", True):
            checkpoint_manager.save_checkpoint(state, "last_model.pth")
            print("✓ Last Checkpoint Saved")
            
        if val_metrics["accuracy"] > best_val_acc:
            best_val_acc = val_metrics["accuracy"]
            best_epoch = epoch
            if ckpt_cfg.get("save_best_only", True):
                checkpoint_manager.save_checkpoint(state, "best_model.pth")
                print("✓ Best Model Updated")
                
        print(f"Best Validation Accuracy: {best_val_acc * 100:.2f}%")
        
        # Tensorboard
        writer.add_scalar("Loss/train", avg_train_loss, epoch)
        writer.add_scalar("Loss/val", val_metrics["loss"], epoch)
        writer.add_scalar("Accuracy/train", train_acc, epoch)
        writer.add_scalar("Accuracy/val", val_metrics["accuracy"], epoch)
        writer.add_scalar("Learning_Rate", new_lr, epoch)
        
        history.append({
            "epoch": epoch, "train_loss": avg_train_loss, "train_acc": train_acc,
            "val_loss": val_metrics["loss"], "val_acc": val_metrics["accuracy"],
            "learning_rate": new_lr, "time": epoch_dur
        })
        
        # Early stopping
        early_stopping(val_metrics["loss"])
        if early_stopping.early_stop:
            print(f"\nEarlyStopping Counter: {early_stopping.counter}")
            print(f"✓ EarlyStopping Triggered")
            break
        else:
            patience_rem = early_stopping.patience - early_stopping.counter
            if early_stopping.counter == 0:
                print("✓ EarlyStopping Reset")
            else:
                print(f"EarlyStopping Counter: {early_stopping.counter} | Patience Remaining: {patience_rem}")
        print("-" * 60 + "\n")

    writer.close()
    
    # ---------------------------------------------------------
    # Save history inside experiment directory
    # ---------------------------------------------------------
    experiment.save_history(history)
    
    print("\nTraining Finished.")
    print("Loading Best Model for Final Evaluation...")
    best_model_path = experiment.experiment_dir / "best_model.pth"
    if best_model_path.exists():
        checkpoint = checkpoint_manager.load_checkpoint("best_model.pth", map_location=device)
        model.load_state_dict(checkpoint["model_state"])
        print(f"✓ Loaded best model from epoch {checkpoint['epoch']}")
    
    print("Evaluating Best Model on Test Set...")
    test_metrics, test_targets, test_preds = evaluate_model(model, test_loader, device, loss_fn)
    
    # Save metrics inside experiment directory
    experiment.save_metrics(test_metrics)
    
    # Generate charts inside experiment directory
    fig_dir = experiment.experiment_dir / "figures"
    fig_dir.mkdir(parents=True, exist_ok=True)
    plot_confusion_matrix(test_targets, test_preds, classes, fig_dir)
    plot_curves(history, fig_dir)
    
    # Also generate in the shared outputs directory for global reporting
    shared_fig_dir = Path(f"outputs/figures/{model_name}_{dataset_name}")
    shared_fig_dir.mkdir(parents=True, exist_ok=True)
    plot_confusion_matrix(test_targets, test_preds, classes, shared_fig_dir)
    plot_curves(history, shared_fig_dir)
    
    clf_report = classification_report(test_targets, test_preds, labels=range(len(classes)), target_names=classes, zero_division=0)
    
    report_dir = Path("outputs/reports")
    report_dir.mkdir(parents=True, exist_ok=True)
    with open(report_dir / f"classification_report_{model_name}.txt", "w") as f:
        f.write(clf_report)
    with open(report_dir / f"metrics_{model_name}.json", "w") as f:
        json.dump(test_metrics, f, indent=4)
        
    total_time = time.time() - start_time
    avg_epoch_time = total_time / len(history) if history else 0
    
    # ---------------------------------------------------------
    # Automated Summary Reporting
    # ---------------------------------------------------------
    print("\n" + "="*60)
    print("TRAINING COMPLETION SUMMARY")
    print("="*60)
    print(f"✓ Experiment ID: {experiment.experiment_id}")
    print(f"✓ Experiment Dir: {experiment.experiment_dir}")
    print(f"✓ Best Epoch: {best_epoch}")
    print(f"✓ Best Validation Accuracy: {best_val_acc*100:.2f}%")
    print(f"✓ Test Accuracy: {test_metrics['accuracy']*100:.2f}%")
    print(f"✓ Precision: {test_metrics['precision']*100:.2f}%")
    print(f"✓ Recall: {test_metrics['recall']*100:.2f}%")
    print(f"✓ F1 Score: {test_metrics['f1_score']*100:.2f}%")
    print(f"✓ Total Training Time: {total_time/3600:.2f}h")
    print(f"✓ Model Size: {model_size_mb:.2f} MB")
    print(f"✓ Number of Parameters: {total_params:,}")
    print(f"✓ Checkpoint Location: {best_model_path}")
    print(f"✓ TensorBoard Log Location: {tb_dir}")
    print(f"✓ Report Location: {report_dir}")
    print("="*60 + "\n")
    
    status_str = "Early Stopped" if (early_stopping and early_stopping.early_stop) else "Completed"
    
    reporter = TrainingReporter(output_dir=str(report_dir))
    reporter.append_record({
        "Model": model_name,
        "Dataset": dataset_name,
        "Task": "Static Sign Classification",
        "Number of Classes": len(classes),
        "Epochs Configured": epochs,
        "Epochs Completed": len(history),
        "Best Epoch": best_epoch,
        "Best Validation Accuracy": f"{best_val_acc*100:.2f}%",
        "Best Validation Loss": min(h["val_loss"] for h in history) if history else 0.0,
        "Test Accuracy": f"{test_metrics['accuracy']*100:.2f}%",
        "Precision": f"{test_metrics['precision']*100:.2f}%",
        "Recall": f"{test_metrics['recall']*100:.2f}%",
        "F1 Score": f"{test_metrics['f1_score']*100:.2f}%",
        "Training Loss": history[-1]["train_loss"] if history else 0.0,
        "Test Loss": test_metrics["loss"],
        "Total Parameters": total_params,
        "Trainable Parameters": trainable_params,
        "Model Size (MB)": f"{model_size_mb:.2f}",
        "Optimizer": type(optimizer).__name__,
        "Scheduler": type(scheduler).__name__,
        "Learning Rate": train_cfg.get("learning_rate", 0.001),
        "Batch Size": batch_size,
        "Image Size": "224x224",
        "Training Device": str(device).upper(),
        "Training Time": f"{total_time/3600:.2f}h",
        "Average Epoch Time": f"{avg_epoch_time:.2f}s",
        "Checkpoint Path": str(best_model_path),
        "TensorBoard Log Path": str(tb_dir),
        "Training Report Path": str(report_dir / f"training_report_{model_name}.md"),
        "Training Date": datetime.now().strftime("%Y-%m-%d %H:%M:%S"),
        "Git Commit SHA": os.popen("git rev-parse --short HEAD").read().strip() if os.path.exists(".git") else "N/A",
        "Training Status": status_str,
        "Experiment ID": experiment.experiment_id,
        "Experiment Directory": str(experiment.experiment_dir),
    })
    
    print("✓ training_summary.csv updated.")
    print("✓ training_summary.md updated.")
    print("✓ experiment_registry.csv updated.")
    print("✓ experiment_registry.md updated.")
