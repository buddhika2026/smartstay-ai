"""
SmartStay AI — Model Evaluation.

Calculates classification metrics and generates publication-quality
evaluation plots saved as PNG artifacts.
"""

from __future__ import annotations

import logging

import matplotlib
matplotlib.use("Agg")

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.metrics import (
    accuracy_score,
    average_precision_score,
    classification_report,
    confusion_matrix,
    f1_score,
    precision_recall_curve,
    precision_score,
    recall_score,
    roc_auc_score,
    roc_curve,
)
from sklearn.pipeline import Pipeline

from src.config import (
    ARTIFACT_DIR,
    CLASS_DIST_PATH,
    CONFUSION_MATRIX_PATH,
    FEATURE_IMPORTANCE_PATH,
    PR_CURVE_PATH,
    ROC_CURVE_PATH,
)

logger = logging.getLogger(__name__)

# ── Colour palette ──
COLOURS = {
    "primary": "#4F46E5",
    "secondary": "#7C3AED",
    "success": "#059669",
    "danger": "#DC2626",
    "muted": "#6B7280",
    "bg": "#F9FAFB",
}


def evaluate_model(
    y_true: np.ndarray,
    y_pred: np.ndarray,
    y_proba: np.ndarray | None = None,
) -> dict[str, float]:
    """Compute standard classification metrics.

    Parameters
    ----------
    y_true : array-like
        True binary labels.
    y_pred : array-like
        Predicted binary labels.
    y_proba : array-like or None
        Predicted probabilities for the positive class.

    Returns
    -------
    dict
        Metric name → value (rounded to 4 dp).
    """
    metrics: dict[str, float] = {
        "accuracy": round(float(accuracy_score(y_true, y_pred)), 4),
        "precision": round(float(precision_score(y_true, y_pred, zero_division=0)), 4),
        "recall": round(float(recall_score(y_true, y_pred, zero_division=0)), 4),
        "f1": round(float(f1_score(y_true, y_pred, zero_division=0)), 4),
    }

    if y_proba is not None:
        metrics["roc_auc"] = round(float(roc_auc_score(y_true, y_proba)), 4)
        metrics["pr_auc"] = round(
            float(average_precision_score(y_true, y_proba)), 4
        )
    else:
        metrics["roc_auc"] = 0.0
        metrics["pr_auc"] = 0.0

    return metrics


# ──────────────────────────────────────────────
# Plot Helpers
# ──────────────────────────────────────────────

def _style_ax(ax: plt.Axes, title: str, xlabel: str, ylabel: str) -> None:
    """Apply consistent styling to a matplotlib axes."""
    ax.set_title(title, fontsize=14, fontweight="bold", pad=12)
    ax.set_xlabel(xlabel, fontsize=11)
    ax.set_ylabel(ylabel, fontsize=11)
    ax.grid(True, alpha=0.3)


def plot_confusion_matrix(y_true: np.ndarray, y_pred: np.ndarray) -> None:
    """Save a confusion matrix heatmap."""
    cm = confusion_matrix(y_true, y_pred)
    fig, ax = plt.subplots(figsize=(6, 5))

    im = ax.imshow(cm, interpolation="nearest", cmap="Blues")
    fig.colorbar(im, ax=ax, fraction=0.046, pad=0.04)

    labels = ["Not Cancelled", "Cancelled"]
    tick_marks = np.arange(len(labels))
    ax.set_xticks(tick_marks)
    ax.set_xticklabels(labels, fontsize=10)
    ax.set_yticks(tick_marks)
    ax.set_yticklabels(labels, fontsize=10)

    # Annotate cells
    thresh = cm.max() / 2.0
    for i in range(cm.shape[0]):
        for j in range(cm.shape[1]):
            ax.text(
                j, i, format(cm[i, j], "d"),
                ha="center", va="center", fontsize=13, fontweight="bold",
                color="white" if cm[i, j] > thresh else "black",
            )

    _style_ax(ax, "Confusion Matrix", "Predicted Label", "True Label")
    fig.tight_layout()
    fig.savefig(CONFUSION_MATRIX_PATH, dpi=150, bbox_inches="tight")
    plt.close(fig)
    logger.info("Saved confusion matrix to %s", CONFUSION_MATRIX_PATH)


def plot_roc_curve(y_true: np.ndarray, y_proba: np.ndarray) -> None:
    """Save a ROC curve plot."""
    fpr, tpr, _ = roc_curve(y_true, y_proba)
    auc = roc_auc_score(y_true, y_proba)

    fig, ax = plt.subplots(figsize=(7, 5))
    ax.plot(fpr, tpr, color=COLOURS["primary"], lw=2, label=f"ROC (AUC = {auc:.4f})")
    ax.plot([0, 1], [0, 1], color=COLOURS["muted"], lw=1, linestyle="--", label="Random")
    ax.fill_between(fpr, tpr, alpha=0.10, color=COLOURS["primary"])
    _style_ax(ax, "ROC Curve", "False Positive Rate", "True Positive Rate")
    ax.legend(loc="lower right", fontsize=10)
    fig.tight_layout()
    fig.savefig(ROC_CURVE_PATH, dpi=150, bbox_inches="tight")
    plt.close(fig)
    logger.info("Saved ROC curve to %s", ROC_CURVE_PATH)


def plot_precision_recall_curve(y_true: np.ndarray, y_proba: np.ndarray) -> None:
    """Save a precision-recall curve plot."""
    precision_vals, recall_vals, _ = precision_recall_curve(y_true, y_proba)
    pr_auc = average_precision_score(y_true, y_proba)

    fig, ax = plt.subplots(figsize=(7, 5))
    ax.plot(recall_vals, precision_vals, color=COLOURS["secondary"], lw=2,
            label=f"PR (AUC = {pr_auc:.4f})")
    ax.fill_between(recall_vals, precision_vals, alpha=0.10, color=COLOURS["secondary"])
    _style_ax(ax, "Precision-Recall Curve", "Recall", "Precision")
    ax.legend(loc="lower left", fontsize=10)
    fig.tight_layout()
    fig.savefig(PR_CURVE_PATH, dpi=150, bbox_inches="tight")
    plt.close(fig)
    logger.info("Saved PR curve to %s", PR_CURVE_PATH)


def plot_class_distribution(y: pd.Series) -> None:
    """Save a target class bar chart."""
    counts = y.value_counts().sort_index()

    fig, ax = plt.subplots(figsize=(6, 4))
    colours = [COLOURS["success"], COLOURS["danger"]]
    bars = ax.bar(
        ["Not Cancelled (0)", "Cancelled (1)"],
        counts.values,
        color=colours,
        edgecolor="white",
        linewidth=1.2,
    )
    for bar, val in zip(bars, counts.values):
        ax.text(
            bar.get_x() + bar.get_width() / 2, bar.get_height() + 50,
            f"{val:,}", ha="center", va="bottom", fontsize=11, fontweight="bold",
        )
    _style_ax(ax, "Target Class Distribution", "Booking Status", "Count")
    fig.tight_layout()
    fig.savefig(CLASS_DIST_PATH, dpi=150, bbox_inches="tight")
    plt.close(fig)
    logger.info("Saved class distribution to %s", CLASS_DIST_PATH)


# ──────────────────────────────────────────────
# Feature Importance
# ──────────────────────────────────────────────

def extract_feature_importance(
    pipeline: Pipeline, feature_names: list[str]
) -> pd.DataFrame | None:
    """Extract feature importance or coefficients from the fitted pipeline.

    Returns
    -------
    pd.DataFrame or None
        DataFrame with columns [feature, importance] sorted descending,
        or None if the classifier type is unsupported.
    """
    classifier = pipeline.named_steps["classifier"]
    preprocessor = pipeline.named_steps["preprocessor"]

    # Get transformed feature names
    try:
        transformed_names = preprocessor.get_feature_names_out()
    except Exception:
        transformed_names = None

    importance = None

    if hasattr(classifier, "feature_importances_"):
        importance = classifier.feature_importances_
    elif hasattr(classifier, "coef_"):
        importance = np.abs(classifier.coef_[0])

    if importance is None:
        return None

    if transformed_names is not None and len(transformed_names) == len(importance):
        names = [str(n) for n in transformed_names]
    else:
        names = [f"feature_{i}" for i in range(len(importance))]

    df = pd.DataFrame({"feature": names, "importance": importance})
    df = df.sort_values("importance", ascending=False).reset_index(drop=True)
    return df


def save_evaluation_artifacts(
    y_test: np.ndarray,
    y_pred: np.ndarray,
    y_proba: np.ndarray | None,
    feature_names: list[str],
    pipeline: Pipeline,
) -> None:
    """Generate and save all evaluation plots and the feature importance CSV."""
    ARTIFACT_DIR.mkdir(parents=True, exist_ok=True)

    plot_confusion_matrix(y_test, y_pred)

    if y_proba is not None:
        plot_roc_curve(y_test, y_proba)
        plot_precision_recall_curve(y_test, y_proba)

    fi = extract_feature_importance(pipeline, feature_names)
    if fi is not None:
        fi.to_csv(FEATURE_IMPORTANCE_PATH, index=False)
        logger.info("Saved feature importance to %s", FEATURE_IMPORTANCE_PATH)
