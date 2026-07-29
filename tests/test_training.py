import pytest
import numpy as np
from signbridge.training.metrics import MetricsCalculator
from signbridge.training.callbacks import EarlyStopping

def test_metrics_calculator():
    y_true = np.array([0, 1, 2, 0])
    y_pred = np.array([0, 1, 1, 0])
    metrics = MetricsCalculator.calculate(y_true, y_pred)
    assert metrics["accuracy"] == 0.75
    assert "f1_score" in metrics

def test_early_stopping():
    es = EarlyStopping(patience=2, min_delta=0.01)
    es(1.0) # Best
    assert not es.early_stop
    es(0.995) # Not improved by delta
    assert not es.early_stop
    es(0.995) # Not improved again -> patience reached
    assert es.early_stop
