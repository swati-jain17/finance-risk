"""Evaluation metrics and diagnostic plot utilities for classification and regression."""

from __future__ import annotations

from pathlib import Path
from typing import Dict, List

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns
from sklearn.metrics import (
    accuracy_score,
    average_precision_score,
    confusion_matrix,
    f1_score,
    mean_absolute_error,
    precision_recall_curve,
    precision_score,
    r2_score,
    roc_auc_score,
    roc_curve,
    root_mean_squared_error,
)


def compute_classification_metrics(
    y_true: np.ndarray, y_pred: np.ndarray, y_prob: np.ndarray | None = None
) -> Dict[str, float]:
    """Compute standard binary classification metrics."""
    metrics = {
        "Accuracy": float(accuracy_score(y_true, y_pred)),
        "Precision": float(precision_score(y_true, y_pred, zero_division=0)),
        "Recall": float(recall_score_safe(y_true, y_pred)),
        "F1": float(f1_score(y_true, y_pred, zero_division=0)),
    }
    if y_prob is not None:
        metrics["ROC-AUC"] = float(roc_auc_score(y_true, y_prob))
        metrics["PR-AUC"] = float(average_precision_score(y_true, y_prob))
    else:
        metrics["ROC-AUC"] = np.nan
        metrics["PR-AUC"] = np.nan
    return metrics


def recall_score_safe(y_true: np.ndarray, y_pred: np.ndarray) -> float:
    """Compute recall with zero_division=0."""
    from sklearn.metrics import recall_score

    return float(recall_score(y_true, y_pred, zero_division=0))


def compute_regression_metrics(
    y_true: np.ndarray, y_pred: np.ndarray
) -> Dict[str, float]:
    """Compute R2, RMSE, and MAE for continuous regression predictions."""
    return {
        "R2": float(r2_score(y_true, y_pred)),
        "RMSE": float(root_mean_squared_error(y_true, y_pred)),
        "MAE": float(mean_absolute_error(y_true, y_pred)),
    }


def sweep_thresholds(
    y_true: np.ndarray, y_prob: np.ndarray, thresholds: List[float] | None = None
) -> pd.DataFrame:
    """Evaluate precision, recall, F1, and accuracy across decision thresholds."""
    if thresholds is None:
        thresholds = [round(t, 1) for t in np.arange(0.1, 1.0, 0.1)]
    rows = []
    for thr in thresholds:
        preds = (y_prob >= thr).astype(int)
        rows.append(
            {
                "Threshold": thr,
                "Accuracy": round(float(accuracy_score(y_true, preds)), 4),
                "Precision": round(float(precision_score(y_true, preds, zero_division=0)), 4),
                "Recall": round(recall_score_safe(y_true, preds), 4),
                "F1": round(float(f1_score(y_true, preds, zero_division=0)), 4),
                "Predicted_Defaults": int(preds.sum()),
            }
        )
    return pd.DataFrame(rows)


def save_classification_plots(
    y_test: np.ndarray,
    model_probs: Dict[str, np.ndarray],
    best_model_name: str,
    best_preds: np.ndarray,
    charts_dir: Path,
) -> None:
    """Save ROC curves, Precision-Recall curve, and Confusion Matrix."""
    charts_dir.mkdir(parents=True, exist_ok=True)

    # 1. Combined ROC curves
    plt.figure(figsize=(8.5, 6))
    for name, probs in model_probs.items():
        fpr, tpr, _ = roc_curve(y_test, probs)
        auc_val = roc_auc_score(y_test, probs)
        plt.plot(fpr, tpr, lw=2, label=f"{name} (AUC = {auc_val:.3f})")
    plt.plot([0, 1], [0, 1], "k--", lw=1, label="Random Baseline")
    plt.title("ROC Curves — All Classification Models", fontweight="bold")
    plt.xlabel("False Positive Rate")
    plt.ylabel("True Positive Rate (Recall)")
    plt.legend(loc="lower right")
    plt.tight_layout()
    plt.savefig(charts_dir / "clf_roc_curves.png", dpi=150)
    plt.close()

    # 2. Precision-Recall curve for best classifier
    best_prob = model_probs[best_model_name]
    prec, rec, _ = precision_recall_curve(y_test, best_prob)
    ap = average_precision_score(y_test, best_prob)
    plt.figure(figsize=(7.5, 5.2))
    plt.plot(rec, prec, color="#2563EB", lw=2.2, label=f"{best_model_name} (AP = {ap:.3f})")
    plt.axhline(float(np.mean(y_test)), color="gray", linestyle="--", label="No-Skill Baseline")
    plt.title(f"Precision-Recall Curve — {best_model_name}", fontweight="bold")
    plt.xlabel("Recall (Default Class)")
    plt.ylabel("Precision (Default Class)")
    plt.legend()
    plt.tight_layout()
    plt.savefig(charts_dir / "clf_pr_curve.png", dpi=150)
    plt.close()

    # 3. Confusion matrix
    cm = confusion_matrix(y_test, best_preds)
    plt.figure(figsize=(6, 5))
    sns.heatmap(
        cm,
        annot=True,
        fmt="d",
        cmap="Blues",
        xticklabels=["Non-Default (0)", "Default (1)"],
        yticklabels=["Non-Default (0)", "Default (1)"],
    )
    plt.title(f"Confusion Matrix — {best_model_name}", fontweight="bold")
    plt.xlabel("Predicted Label")
    plt.ylabel("Actual Label")
    plt.tight_layout()
    plt.savefig(charts_dir / "clf_confusion_matrix.png", dpi=150)
    plt.close()


def save_regression_plots(
    y_test: np.ndarray,
    y_pred: np.ndarray,
    model_name: str,
    charts_dir: Path,
) -> None:
    """Save Actual-vs-Predicted and Residual plots for regression."""
    charts_dir.mkdir(parents=True, exist_ok=True)
    residuals = y_test - y_pred

    fig, axes = plt.subplots(1, 2, figsize=(13.5, 5.2))
    axes[0].scatter(y_test, y_pred, alpha=0.4, s=18, color="#0F2942")
    lims = [min(y_test.min(), y_pred.min()), max(y_test.max(), y_pred.max())]
    axes[0].plot(lims, lims, "r--", lw=1.8, label="45° Ideal Fit")
    axes[0].set_title(f"Actual vs Predicted — {model_name}", fontweight="bold")
    axes[0].set_xlabel("Actual Credit Risk Score")
    axes[0].set_ylabel("Predicted Credit Risk Score")
    axes[0].legend()

    axes[1].scatter(y_pred, residuals, alpha=0.4, s=18, color="#2563EB")
    axes[1].axhline(0, color="red", linestyle="--", lw=1.5)
    axes[1].set_title(f"Residuals vs Predicted — {model_name}", fontweight="bold")
    axes[1].set_xlabel("Predicted Credit Risk Score")
    axes[1].set_ylabel("Residual (Actual - Predicted)")

    plt.tight_layout()
    plt.savefig(charts_dir / "reg_diagnostics.png", dpi=150)
    plt.close()
