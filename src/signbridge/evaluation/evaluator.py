import torch
import torch.nn as nn
from torch.utils.data import DataLoader
from tqdm import tqdm
from signbridge.training.metrics import MetricsCalculator
import numpy as np

def evaluate_model(model: nn.Module, data_loader: DataLoader, device: torch.device, loss_fn: nn.Module):
    model.eval()
    val_loss = 0.0
    correct = 0
    total = 0
    all_preds = []
    all_targets = []
    
    with torch.no_grad():
        for x, y in data_loader:
            x, y = x.to(device), y.to(device)
            logits = model(x)
            loss = loss_fn(logits, y)
            val_loss += loss.item()
            
            preds = torch.argmax(logits, dim=1)
            correct += (preds == y).sum().item()
            total += y.size(0)
            
            all_preds.extend(preds.cpu().numpy())
            all_targets.extend(y.cpu().numpy())
            
    metrics = MetricsCalculator.calculate(np.array(all_targets), np.array(all_preds))
    metrics["loss"] = val_loss / len(data_loader) if len(data_loader) > 0 else 0.0
    metrics["accuracy"] = correct / total if total > 0 else 0.0
    
    return metrics, all_targets, all_preds
