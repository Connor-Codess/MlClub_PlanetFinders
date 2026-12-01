"""Evaluate a trained model on the held-out test set.

The decision threshold is chosen on the validation split (the one that maximizes F1) and then
applied unchanged to the test split, so the test numbers are not tuned on test data.

Example:
    python evaluate.py --output-dir runs/run1

Writes to --output-dir (with a suffix such as _best_pr when --checkpoint is not best.pt):
    metrics.json            test metrics at 0.5 and at the validation-chosen threshold, per-label summary,
                            and AUC-ROC of planets against each kind of non-planet separately
    scores_test.csv         one score per test light curve
    roc.png, pr.png         ROC and precision-recall curves
    score_histogram.png     score distribution for each label
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import matplotlib
import numpy as np
import pandas as pd

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
from sklearn.metrics import precision_recall_curve, roc_curve  # noqa: E402

from planetfinder.data import load_split  # noqa: E402
from planetfinder.inference import get_device, load_model, score_split  # noqa: E402
from planetfinder.metrics import (auc_by_negative_label, best_f1_threshold, binary_metrics,  # noqa: E402
                                  per_label_summary)


def plot_curves(targets: np.ndarray, scores: np.ndarray, labels: np.ndarray, threshold: float, out: Path,
                suffix: str = "") -> None:
    fpr, tpr, _ = roc_curve(targets, scores)
    plt.figure(figsize=(5, 5))
    plt.plot(fpr, tpr, lw=2)
    plt.plot([0, 1], [0, 1], "--", color="gray", lw=1)
    plt.xlabel("False positive rate")
    plt.ylabel("True positive rate (planet recall)")
    plt.title("ROC curve, test set")
    plt.tight_layout()
    plt.savefig(out / f"roc{suffix}.png", dpi=150)
    plt.close()

    precision, recall, _ = precision_recall_curve(targets, scores)
    plt.figure(figsize=(5, 5))
    plt.plot(recall, precision, lw=2)
    plt.xlabel("Recall")
    plt.ylabel("Precision")
    plt.title("Precision-recall curve, test set")
    plt.tight_layout()
    plt.savefig(out / f"pr{suffix}.png", dpi=150)
    plt.close()

    plt.figure(figsize=(7, 4))
    bins = np.linspace(0, 1, 41)
    for label in np.unique(labels):
        plt.hist(scores[labels == label], bins=bins, histtype="step", lw=2, density=True, label=str(label))
    plt.axvline(threshold, color="black", ls="--", lw=1, label=f"threshold {threshold:.2f}")
    plt.xlabel("Planet score")
    plt.ylabel("Density")
    plt.yscale("log")
    plt.legend()
    plt.title("Score distribution by label, test set")
    plt.tight_layout()
    plt.savefig(out / f"score_histogram{suffix}.png", dpi=150)
    plt.close()


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--output-dir", required=True, help="training folder containing best.pt")
    parser.add_argument("--checkpoint", default=None,
                        help="default: <output-dir>/best.pt; e.g. best_pr.pt writes metrics_best_pr.json etc.")
    parser.add_argument("--data", default=None, help="dataset id or local folder (default: from the checkpoint)")
    parser.add_argument("--cache-dir", default=None)
    parser.add_argument("--max-rows", type=int, default=0)
    parser.add_argument("--batch-size", type=int, default=64)
    args = parser.parse_args()

    out = Path(args.output_dir)
    device = get_device()
    checkpoint = Path(args.checkpoint or out / "best.pt")
    suffix = "" if checkpoint.stem == "best" else f"_{checkpoint.stem}"
    model, cfg, payload = load_model(checkpoint, device)
    data = args.data or cfg.data
    cache_dir = args.cache_dir or cfg.cache_dir
    print(f"Evaluating {checkpoint.name} (epoch {payload.get('epoch')}) on {device}", flush=True)

    val = load_split(data, "validation", cache_dir, args.max_rows)
    test = load_split(data, "test", cache_dir, args.max_rows)
    val_scores = score_split(model, val, device, args.batch_size)
    test_scores = score_split(model, test, device, args.batch_size)

    val_targets = val.label == cfg.positive_label
    test_targets = test.label == cfg.positive_label
    threshold = best_f1_threshold(val_targets, val_scores)

    results = {
        "checkpoint_epoch": payload.get("epoch"),
        "validation_threshold": threshold,
        "test_at_0.5": binary_metrics(test_targets, test_scores, 0.5),
        "test_at_validation_threshold": binary_metrics(test_targets, test_scores, threshold),
        "test_per_label": per_label_summary(test.label, test_scores, threshold),
        "test_auc_by_negative_label": auc_by_negative_label(test.label, test_scores, cfg.positive_label),
        "validation_auc_by_negative_label": auc_by_negative_label(val.label, val_scores, cfg.positive_label),
        "validation_at_validation_threshold": binary_metrics(val_targets, val_scores, threshold),
    }
    results["checkpoint"] = checkpoint.name
    (out / f"metrics{suffix}.json").write_text(json.dumps(results, indent=2))
    pd.DataFrame({"tic_id": test.tic_id, "sector": test.sector, "label": test.label,
                  "score": test_scores}).to_csv(out / f"scores_test{suffix}.csv", index=False)
    plot_curves(test_targets, test_scores, test.label, threshold, out, suffix)

    m = results["test_at_validation_threshold"]
    print(f"Test AUC-ROC {m['auc_roc']:.4f}, PR-AUC {m['pr_auc']:.4f}, "
          f"F1 {m['f1']:.3f} (precision {m['precision']:.3f}, recall {m['recall']:.3f}) "
          f"at threshold {threshold:.3f} chosen on validation")
    for label, s in results["test_per_label"].items():
        print(f"  {label:18s} n={s['count']:6d}  mean score {s['mean_score']:.3f}  "
              f"flagged as planet {s['flagged_fraction']:.1%}")
    print("Test AUC-ROC of planets against each kind of non-planet:")
    for name, auc in results["test_auc_by_negative_label"].items():
        print(f"  {name:32s} {auc:.4f}")
    print(f"Saved metrics{suffix}.json, scores_test{suffix}.csv and plots to {out}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
