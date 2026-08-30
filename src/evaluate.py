"""
Evaluation and Visualization Module
Computes clinical metrics (Accuracy, Sensitivity, Specificity, F1, ROC-AUC) and plots diagnostics.
"""

import numpy as np
from sklearn.metrics import (
    accuracy_score,
    precision_score,
    recall_score,
    f1_score,
    roc_auc_score,
    confusion_matrix,
    roc_curve,
    classification_report,
)


def evaluate_predictions(y_true, y_pred, y_prob=None):
    """
    Compute comprehensive diagnostic performance metrics.
    
    Parameters:
        y_true (array-like): Ground truth binary labels.
        y_pred (array-like): Predicted binary class labels.
        y_prob (array-like, optional): Predicted probabilities for positive class (AD).
        
    Returns:
        dict: Performance metrics dictionary.
    """
    cm = confusion_matrix(y_true, y_pred)
    tn, fp, fn, tp = cm.ravel() if cm.shape == (2, 2) else (0, 0, 0, 0)

    acc = accuracy_score(y_true, y_pred)
    prec = precision_score(y_true, y_pred, zero_division=0)
    sens = recall_score(y_true, y_pred, zero_division=0)  # Sensitivity / Recall
    spec = tn / (tn + fp) if (tn + fp) > 0 else 0.0
    f1 = f1_score(y_true, y_pred, zero_division=0)

    auc_score = 0.0
    if y_prob is not None:
        try:
            auc_score = roc_auc_score(y_true, y_prob)
        except ValueError:
            auc_score = 0.0

    return {
        "accuracy": float(acc),
        "precision": float(prec),
        "sensitivity": float(sens),
        "specificity": float(spec),
        "f1_score": float(f1),
        "roc_auc": float(auc_score),
        "true_positives": int(tp),
        "true_negatives": int(tn),
        "false_positives": int(fp),
        "false_negatives": int(fn),
    }


def print_evaluation_summary(metrics, model_name="Classifier"):
    """
    Print formatted evaluation summary table.
    """
    print("=" * 60)
    print(f"Performance Evaluation Summary: {model_name}")
    print("=" * 60)
    print(f"Accuracy:    {metrics['accuracy'] * 100:.2f}%")
    print(f"Sensitivity: {metrics['sensitivity'] * 100:.2f}% (Recall for AD)")
    print(f"Specificity: {metrics['specificity'] * 100:.2f}% (True Negative Rate)")
    print(f"Precision:   {metrics['precision'] * 100:.2f}%")
    print(f"F1-Score:    {metrics['f1_score']:.4f}")
    if metrics["roc_auc"] > 0:
        print(f"ROC-AUC:     {metrics['roc_auc']:.4f}")
    print("-" * 60)
    print(f"TP: {metrics['true_positives']} | FP: {metrics['false_positives']} | TN: {metrics['true_negatives']} | FN: {metrics['false_negatives']}")
    print("=" * 60)


def plot_confusion_matrix(y_true, y_pred, class_names=None, save_path=None, title="Confusion Matrix"):
    """
    Generate and optionally save a visual confusion matrix heatmap.
    """
    try:
        import matplotlib.pyplot as plt
        import seaborn as sns
    except ImportError:
        print("Warning: matplotlib/seaborn not installed. Please install requirements to plot confusion matrix.")
        return None, None

    if class_names is None:
        class_names = ["Healthy Control", "Alzheimer Disease"]

    cm = confusion_matrix(y_true, y_pred)
    fig, ax = plt.subplots(figsize=(6, 5))
    sns.heatmap(
        cm,
        annot=True,
        fmt="d",
        cmap="Blues",
        xticklabels=class_names,
        yticklabels=class_names,
        ax=ax,
        cbar=False,
    )
    ax.set_title(title, fontsize=13, fontweight="bold", pad=12)
    ax.set_xlabel("Predicted Label", fontsize=11)
    ax.set_ylabel("True Label", fontsize=11)
    plt.tight_layout()

    if save_path:
        plt.savefig(save_path, dpi=300, bbox_inches="tight")
        print(f"Confusion matrix saved to {save_path}")

    return fig, ax


def plot_roc_curve(y_true, y_prob, model_name="Model", save_path=None):
    """
    Generate and optionally save a Receiver Operating Characteristic (ROC) curve.
    """
    try:
        import matplotlib.pyplot as plt
    except ImportError:
        print("Warning: matplotlib not installed. Please install requirements to plot ROC curve.")
        return None, None

    fpr, tpr, _ = roc_curve(y_true, y_prob)
    auc_val = roc_auc_score(y_true, y_prob)

    fig, ax = plt.subplots(figsize=(6, 5))
    ax.plot(fpr, tpr, color="#1f77b4", lw=2, label=f"{model_name} (AUC = {auc_val:.3f})")
    ax.plot([0, 1], [0, 1], color="grey", lw=1.5, linestyle="--", label="Random Chance (AUC = 0.500)")
    ax.set_xlim([0.0, 1.0])
    ax.set_ylim([0.0, 1.05])
    ax.set_xlabel("False Positive Rate (1 - Specificity)", fontsize=11)
    ax.set_ylabel("True Positive Rate (Sensitivity)", fontsize=11)
    ax.set_title(f"ROC Curve - {model_name}", fontsize=13, fontweight="bold", pad=12)
    ax.legend(loc="lower right", frameon=True)
    ax.grid(alpha=0.3)
    plt.tight_layout()

    if save_path:
        plt.savefig(save_path, dpi=300, bbox_inches="tight")
        print(f"ROC curve saved to {save_path}")

    return fig, ax
