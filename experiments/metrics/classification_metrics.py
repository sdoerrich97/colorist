"""Classification metrics for the downstream classifier evaluation.

Moved verbatim out of ``experiments/classifier_evaluation.py`` so the numbers
that reach the paper can be unit-tested without importing torch, accelerate and
the dataset layer. ``classifier_evaluation.py`` re-exports these names, so the
CLI and every job script keep working unchanged.

These functions are pure numpy/sklearn and must stay that way.
"""

from __future__ import annotations

import numpy as np
from sklearn.metrics import accuracy_score, balanced_accuracy_score, roc_auc_score


# =============================================================================
# Calibration Metrics
# =============================================================================
def compute_ece(
    y_true: np.ndarray,
    y_pred: np.ndarray,
    num_classes: int,
    task_type: str,
    n_bins: int = 15
) -> float:
    """
    Compute Expected Calibration Error (ECE).

    ECE measures the difference between predicted confidence and actual accuracy,
    weighted by the proportion of samples in each confidence bin.

    Args:
        y_true: Ground truth labels
        y_pred: Predicted probabilities (softmax/sigmoid output)
        num_classes: Number of classes
        task_type: Task type ("multi-class", "multi-label", etc.)
        n_bins: Number of bins for calibration (default: 15)

    Returns:
        ECE value (lower is better, 0 is perfectly calibrated)
    """
    if task_type == "multi-label":
        # For multi-label, compute ECE per label and average
        n_labels = y_pred.shape[1]
        ece_per_label = []

        for i in range(n_labels):
            probs = y_pred[:, i]
            labels = y_true[:, i]
            ece_i = _compute_binary_ece(labels, probs, n_bins)
            ece_per_label.append(ece_i)

        return float(np.mean(ece_per_label))

    elif num_classes == 2 or task_type in ["binary-class"]:
        # Binary classification - use probability of positive class
        probs = y_pred[:, -1] if y_pred.ndim > 1 else y_pred
        labels = y_true.squeeze()
        return _compute_binary_ece(labels, probs, n_bins)

    else:
        # Multi-class classification
        return _compute_multiclass_ece(y_true.squeeze(), y_pred, n_bins)


def _compute_binary_ece(
    y_true: np.ndarray,
    y_prob: np.ndarray,
    n_bins: int = 15
) -> float:
    """
    Compute ECE for binary classification.

    Args:
        y_true: Binary ground truth labels
        y_prob: Predicted probabilities for positive class
        n_bins: Number of bins

    Returns:
        ECE value
    """
    bin_boundaries = np.linspace(0, 1, n_bins + 1)
    ece = 0.0
    total_samples = len(y_true)

    for i in range(n_bins):
        # Find samples in this bin
        bin_lower = bin_boundaries[i]
        bin_upper = bin_boundaries[i + 1]

        in_bin = (y_prob > bin_lower) & (y_prob <= bin_upper)
        prop_in_bin = np.sum(in_bin) / total_samples

        if prop_in_bin > 0:
            # Average confidence in bin
            avg_confidence = np.mean(y_prob[in_bin])
            # Average accuracy in bin
            avg_accuracy = np.mean(y_true[in_bin])
            # Add to ECE
            ece += prop_in_bin * np.abs(avg_accuracy - avg_confidence)

    return float(ece)


def _compute_multiclass_ece(
    y_true: np.ndarray,
    y_pred: np.ndarray,
    n_bins: int = 15
) -> float:
    """
    Compute ECE for multi-class classification.

    Uses the maximum predicted probability (confidence) for each sample.

    Args:
        y_true: Ground truth class labels
        y_pred: Predicted probabilities for all classes
        n_bins: Number of bins

    Returns:
        ECE value
    """
    # Get predicted class and confidence
    confidences = np.max(y_pred, axis=1)
    predictions = np.argmax(y_pred, axis=1)
    accuracies = (predictions == y_true).astype(float)

    bin_boundaries = np.linspace(0, 1, n_bins + 1)
    ece = 0.0
    total_samples = len(y_true)

    for i in range(n_bins):
        bin_lower = bin_boundaries[i]
        bin_upper = bin_boundaries[i + 1]

        in_bin = (confidences > bin_lower) & (confidences <= bin_upper)
        prop_in_bin = np.sum(in_bin) / total_samples

        if prop_in_bin > 0:
            avg_confidence = np.mean(confidences[in_bin])
            avg_accuracy = np.mean(accuracies[in_bin])
            ece += prop_in_bin * np.abs(avg_accuracy - avg_confidence)

    return float(ece)


# =============================================================================
# Classification Metrics
# =============================================================================
def compute_metrics(
    y_true: np.ndarray,
    y_pred: np.ndarray,
    num_classes: int,
    task_type: str
) -> dict[str, float]:
    """
    Compute classification metrics.

    Args:
        y_true: Ground truth labels
        y_pred: Predicted probabilities (softmax/sigmoid output)
        num_classes: Number of classes
        task_type: Task type (\"multi-class\", \"multi-label\", etc.)

    Returns:
        Dictionary with accuracy, balanced_accuracy, auc, and ece
    """
    # Compute ECE first (uses probabilities directly)
    ece = compute_ece(y_true, y_pred, num_classes, task_type)

    if task_type == "multi-label":
        # Multi-label classification
        # Following MedMNIST evaluator: per-label metrics averaged
        y_pred_labels = (y_pred > 0.5).astype(int)
        n_labels = y_true.shape[1]

        # Per-label accuracy averaged (MedMNIST convention)
        acc_sum = 0.0
        for i in range(n_labels):
            acc_sum += accuracy_score(y_true[:, i], y_pred_labels[:, i])
        accuracy = acc_sum / n_labels
        balanced_acc = accuracy  # Not applicable for multi-label

        # Per-label AUC averaged (MedMNIST convention)
        try:
            auc_sum = 0.0
            for i in range(n_labels):
                auc_sum += roc_auc_score(y_true[:, i], y_pred[:, i])
            auc = auc_sum / n_labels
        except ValueError:
            auc = 0.0  # Handle edge cases (e.g., single-class labels)

    elif num_classes == 2 or task_type in ["binary-class"]:
        # Binary classification
        y_true_squeezed = y_true.squeeze()
        y_pred_labels = (y_pred[:, -1] > 0.5).astype(int)
        accuracy = accuracy_score(y_true_squeezed, y_pred_labels)
        balanced_acc = balanced_accuracy_score(y_true_squeezed, y_pred_labels)
        try:
            auc = roc_auc_score(y_true_squeezed, y_pred[:, -1])
        except ValueError:
            auc = 0.0

    else:
        # Multi-class classification (including ordinal)
        y_true_squeezed = y_true.squeeze()
        y_pred_labels = np.argmax(y_pred, axis=1)
        accuracy = accuracy_score(y_true_squeezed, y_pred_labels)
        balanced_acc = balanced_accuracy_score(y_true_squeezed, y_pred_labels)
        try:
            auc = roc_auc_score(y_true_squeezed, y_pred, multi_class="ovr")
        except ValueError:
            auc = 0.0

    return {
        'accuracy': float(accuracy),
        'balanced_accuracy': float(balanced_acc),
        'auc': float(auc),
        'ece': float(ece)
    }


# =============================================================================
