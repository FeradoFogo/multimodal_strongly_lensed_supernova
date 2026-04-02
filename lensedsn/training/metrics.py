from __future__ import annotations

from typing import Any

import numpy as np
from sklearn.metrics import (
    accuracy_score,
    average_precision_score,
    balanced_accuracy_score,
    confusion_matrix,
    f1_score,
    precision_score,
    recall_score,
    roc_auc_score,
)


def binary_metrics(y_true: np.ndarray, y_prob: np.ndarray, threshold: float = 0.5) -> dict[str, float]:
    y_true = np.asarray(y_true).astype(int)
    y_prob = np.asarray(y_prob).astype(float)
    y_pred = (y_prob >= threshold).astype(int)

    metrics = {
        "accuracy": float(accuracy_score(y_true, y_pred)),
        "balanced_accuracy": float(balanced_accuracy_score(y_true, y_pred)),
        "precision": float(precision_score(y_true, y_pred, zero_division=0)),
        "recall": float(recall_score(y_true, y_pred, zero_division=0)),
        "f1": float(f1_score(y_true, y_pred, zero_division=0)),
    }

    if len(np.unique(y_true)) > 1:
        metrics["auroc"] = float(roc_auc_score(y_true, y_prob))
        metrics["auprc"] = float(average_precision_score(y_true, y_prob))
    else:
        metrics["auroc"] = float("nan")
        metrics["auprc"] = float("nan")

    tn, fp, fn, tp = confusion_matrix(y_true, y_pred, labels=[0, 1]).ravel()
    metrics.update({"tn": int(tn), "fp": int(fp), "fn": int(fn), "tp": int(tp)})
    return metrics


def tune_threshold(y_true: np.ndarray, y_prob: np.ndarray, metric_name: str = "f1") -> tuple[float, dict[str, float]]:
    best_threshold = 0.5
    best_score = -np.inf
    best_metrics: dict[str, float] = {}
    for threshold in np.linspace(0.05, 0.95, 91):
        metrics = binary_metrics(y_true, y_prob, threshold=float(threshold))
        score = metrics[metric_name]
        if np.isnan(score):
            continue
        if score > best_score:
            best_score = score
            best_threshold = float(threshold)
            best_metrics = metrics
    return best_threshold, best_metrics


def history_row(epoch: int, train_loss: float, val_loss: float, metrics: dict[str, Any]) -> dict[str, Any]:
    row = {"epoch": int(epoch), "train_loss": float(train_loss), "val_loss": float(val_loss)}
    row.update(metrics)
    return row
