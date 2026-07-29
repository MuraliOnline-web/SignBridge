from sklearn.metrics import classification_report, confusion_matrix
import numpy as np

class AdvancedMetrics:
    """Calculates advanced evaluation metrics for reporting."""
    
    @staticmethod
    def get_classification_report(y_true: np.ndarray, y_pred: np.ndarray, target_names: list) -> str:
        return classification_report(y_true, y_pred, target_names=target_names, zero_division=0)
        
    @staticmethod
    def get_confusion_matrix(y_true: np.ndarray, y_pred: np.ndarray) -> np.ndarray:
        return confusion_matrix(y_true, y_pred)
