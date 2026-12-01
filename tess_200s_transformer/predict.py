"""Score preprocessed light curves with a trained model.

Input must be preprocessed the same way as the training set (see data_pipeline/), stored as
parquet files named <split>-*.parquet in a local folder or a Hugging Face dataset.

Examples:
    python predict.py --checkpoint runs/run1/best.pt --data nyu-planet-finders/tess-ffi-200s-train \
        --split test --output scores.csv
    python predict.py --checkpoint runs/run1/best.pt --data /path/to/folder --split search --output candidates.csv
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import pandas as pd

from planetfinder.data import load_split
from planetfinder.inference import get_device, load_model, score_split


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--checkpoint", required=True)
    parser.add_argument("--data", required=True, help="dataset id or local folder")
    parser.add_argument("--split", required=True, help="file prefix, e.g. train, validation, test")
    parser.add_argument("--output", required=True, help="CSV to write")
    parser.add_argument("--threshold", type=float, default=None,
                        help="flag rows at or above this score (default: from <checkpoint dir>/metrics.json "
                             "if present, else 0.5)")
    parser.add_argument("--cache-dir", default="hf_cache")
    parser.add_argument("--batch-size", type=int, default=64)
    args = parser.parse_args()

    device = get_device()
    model, cfg, _ = load_model(Path(args.checkpoint), device)
    threshold = args.threshold
    stem = Path(args.checkpoint).stem
    metrics_path = Path(args.checkpoint).parent / ("metrics.json" if stem == "best" else f"metrics_{stem}.json")
    if threshold is None and metrics_path.exists():
        threshold = json.loads(metrics_path.read_text())["validation_threshold"]
    threshold = 0.5 if threshold is None else threshold

    split = load_split(args.data, args.split, args.cache_dir)
    scores = score_split(model, split, device, args.batch_size)
    result = pd.DataFrame({"tic_id": split.tic_id, "sector": split.sector, "label": split.label,
                           "score": scores, "flagged": scores >= threshold})
    result.sort_values("score", ascending=False).to_csv(args.output, index=False)
    print(f"Scored {len(result):,} light curves; {int(result.flagged.sum()):,} at or above {threshold:.3f}. "
          f"Wrote {args.output}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
