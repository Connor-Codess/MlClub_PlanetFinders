"""Evaluation metrics for the planet-vs-everything-else classifier."""
from __future__ import annotations

import numpy as np
from sklearn.metrics import (average_precision_score, f1_score, precision_recall_curve,
                             precision_score, recall_score, roc_auc_score)


def binary_metrics(targets: np.ndarray, scores: np.ndarray, threshold: float = 0.5) -> dict:
    """AUC-ROC (the paper's main metric), PR-AUC, and precision/recall/F1 at a threshold."""
    targets = np.asarray(targets).astype(int)
    predicted = (np.asarray(scores) >= threshold).astype(int)
    both_classes = 0 < targets.sum() < len(targets)
    return {
        "auc_roc": float(roc_auc_score(targets, scores)) if both_classes else float("nan"),
        "pr_auc": float(average_precision_score(targets, scores)) if both_classes else float("nan"),
        "f1": float(f1_score(targets, predicted, zero_division=0)),
        "precision": float(precision_score(targets, predicted, zero_division=0)),
        "recall": float(recall_score(targets, predicted, zero_division=0)),
        "threshold": float(threshold),
    }


def best_f1_threshold(targets: np.ndarray, scores: np.ndarray) -> float:
    """Score threshold that maximizes F1. Choose it on validation, then apply it to test."""
    targets = np.asarray(targets).astype(int)
    if not 0 < targets.sum() < len(targets):
        return 0.5
    precision, recall, thresholds = precision_recall_curve(targets, scores)
    f1 = 2 * precision * recall / np.clip(precision + recall, 1e-12, None)
    return float(thresholds[int(np.argmax(f1[:-1]))])


def auc_by_negative_label(labels: np.ndarray, scores: np.ndarray, positive_label: str = "planet") -> dict:
    """AUC-ROC of planets against each kind of non-planet separately.

    The overall AUC is dominated by whichever negative class is most common (non-transit light
    curves), which are the easiest to tell apart from planets. Planets vs eclipsing binaries is the
    hard part, so it needs its own number.
    """
    labels = np.asarray(labels)
    positive = scores[labels == positive_label]
    out = {}
    for label in np.unique(labels):
        if label == positive_label:
            continue
        negative = scores[labels == label]
        if len(positive) and len(negative):
            targets = np.concatenate([np.ones(len(positive)), np.zeros(len(negative))])
            out[f"{positive_label}_vs_{label}"] = float(roc_auc_score(targets, np.concatenate([positive, negative])))
    return out


def per_label_summary(labels: np.ndarray, scores: np.ndarray, threshold: float) -> dict:
    """For each label: how many rows, their mean score, and the fraction flagged as planets.

    For planets the flagged fraction is the recall; for every other label it is the fraction that
    fools the model, which shows whether EBs, false positives or noise are the main confusion.
    """
    out = {}
    for label in np.unique(labels):
        s = scores[labels == label]
        out[str(label)] = {"count": int(len(s)), "mean_score": float(s.mean()),
                           "flagged_fraction": float((s >= threshold).mean())}
    return out
