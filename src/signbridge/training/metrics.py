from sklearn.metrics import accuracy_score, precision_recall_fscore_support
import numpy as np
from typing import Tuple

class MetricsCalculator:
    """Calculates common classification metrics."""
    
    @staticmethod
    def calculate(y_true: np.ndarray, y_pred: np.ndarray) -> dict:
        acc = accuracy_score(y_true, y_pred)
        precision, recall, f1, _ = precision_recall_fscore_support(y_true, y_pred, average='weighted', zero_division=0)
        return {
            "accuracy": acc,
            "precision": precision,
            "recall": recall,
            "f1_score": f1
        }
