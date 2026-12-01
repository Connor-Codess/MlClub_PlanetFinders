"""Break a model's test-set performance down by signal strength, number of transits, depth and more.

Run evaluate.py first; this reads its per-light-curve test scores and joins them with the details
recorded when each light curve was labeled (dip SNR, number of transits in the sector, measured
depth), which are stored in the training dataset repo under label_details/.

Example:
    python evaluate.py --output-dir runs/run2 --checkpoint runs/run2/best_pr.pt
    python analyze.py --output-dir runs/run2 --checkpoint runs/run2/best_pr.pt

For planets the tables show recall (fraction flagged as planets at the validation-chosen
threshold); for eclipsing binaries, false positives and non-transit light curves they show the
fraction wrongly flagged. Bins with few light curves are noisy; the count is shown for each.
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
from sklearn.metrics import roc_auc_score  # noqa: E402

DATASET = "nyu-planet-finders/tess-ffi-200s-train"
DETAIL_FILES = {"planet": "label_details/labels_all.parquet",
                "false_positive": "label_details/labels_all.parquet",
                "eclipsing_binary": "label_details/eb_labels_all.parquet"}
DETAIL_COLUMNS = ["tic_id", "sector", "label", "source", "dip_snr", "n_transits_covered",
                  "depth_ppm_measured", "depth_ppm_catalog"]

BINS = {
    "dip_snr": ([5, 10, 20, 50, 100, np.inf], ["5-10", "10-20", "20-50", "50-100", "100+"]),
    "n_transits_covered": ([0.5, 1.5, 2.5, 3.5, 5.5, np.inf], ["1", "2", "3", "4-5", "6+"]),
    "depth_ppm_measured": ([0, 1000, 3000, 10000, 30000, np.inf],
                           ["<0.1%", "0.1-0.3%", "0.3-1%", "1-3%", ">3%"]),
    "tmag": ([-np.inf, 9, 10, 11, 12, 13, np.inf], ["<9", "9-10", "10-11", "11-12", "12-13", ">13"]),
    "real_fraction": ([0, 0.6, 0.8, 0.95, 1.01], ["<60%", "60-80%", "80-95%", "95-100%"]),
}
TITLES = {
    "dip_snr": "Dip signal-to-noise ratio (in this sector)",
    "n_transits_covered": "Transits or eclipses in the sector",
    "depth_ppm_measured": "Measured depth",
    "tmag": "TESS magnitude (larger = fainter)",
    "real_fraction": "Share of the input that is real data (rest is repeat padding)",
}


def load_details(source: str, cache_dir: str) -> pd.DataFrame:
    """Labeling details for every labeled light curve, from a local folder or the dataset repo."""
    frames = []
    for label, name in DETAIL_FILES.items():
        path = Path(source) / Path(name).name
        if not path.exists():
            from huggingface_hub import hf_hub_download
            path = Path(hf_hub_download(source, name, repo_type="dataset", cache_dir=cache_dir))
        table = pd.read_parquet(path)
        frames.append(table[table.label == label][DETAIL_COLUMNS])
    details = pd.concat(frames, ignore_index=True)
    return details.sort_values("dip_snr", ascending=False).drop_duplicates(["tic_id", "sector", "label"])


def breakdown(df: pd.DataFrame, column: str, threshold: float) -> pd.DataFrame:
    edges, names = BINS[column]
    binned = df.assign(bin=pd.cut(df[column], edges, labels=names, right=False))
    rows = []
    for label, group in binned.groupby("label"):
        for name, part in group.groupby("bin", observed=False):
            if len(part) == 0:
                continue
            rows.append({"label": label, "bin": name, "count": len(part),
                         "mean_score": part.score.mean(),
                         "flagged": (part.score >= threshold).mean()})
    return pd.DataFrame(rows)


def print_table(title: str, table: pd.DataFrame) -> None:
    print(f"\n{title}")
    if table.empty:
        print("  (no data)")
        return
    for label, group in table.groupby("label"):
        what = "recall" if label == "planet" else "wrongly flagged"
        cells = "   ".join(f"{r.bin}: {r.flagged:5.1%} (n={r['count']})" for _, r in group.iterrows())
        print(f"  {label:17s} {what:15s} {cells}")


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--output-dir", required=True, help="training folder where evaluate.py wrote its results")
    parser.add_argument("--checkpoint", default=None, help="the checkpoint evaluated (default best.pt)")
    parser.add_argument("--details", default=DATASET, help="dataset repo or local folder with label details")
    parser.add_argument("--cache-dir", default="hf_cache")
    args = parser.parse_args()

    out = Path(args.output_dir)
    stem = Path(args.checkpoint).stem if args.checkpoint else "best"
    suffix = "" if stem == "best" else f"_{stem}"
    scores_path, metrics_path = out / f"scores_test{suffix}.csv", out / f"metrics{suffix}.json"
    if not scores_path.exists():
        raise SystemExit(f"{scores_path} not found; run evaluate.py with the same --checkpoint first")
    metrics = json.loads(metrics_path.read_text())
    threshold = metrics["validation_threshold"]
    scores = pd.read_csv(scores_path)

    test_meta = None
    try:
        from planetfinder.data import split_files
        import pyarrow.parquet as pq
        files = split_files(json.loads((out / "config.json").read_text())["data"], "test", args.cache_dir)
        test_meta = pd.concat([pq.read_table(f, columns=["tic_id", "sector", "tmag", "n_real", "flux"])
                               .to_pandas() for f in files], ignore_index=True)
        test_meta["real_fraction"] = test_meta.n_real / test_meta.flux.map(len)
        test_meta = test_meta.drop(columns=["flux", "n_real"])
    except Exception as exc:
        print(f"Note: brightness and padding breakdowns skipped ({exc})")

    details = load_details(args.details, args.cache_dir)
    df = scores.merge(details, on=["tic_id", "sector", "label"], how="left")
    if test_meta is not None:
        df = df.merge(test_meta, on=["tic_id", "sector"], how="left")
    missing = df[df.label != "non_transit"].dip_snr.isna().sum()

    print(f"Checkpoint {metrics.get('checkpoint', stem + '.pt')} (epoch {metrics.get('checkpoint_epoch')}), "
          f"threshold {threshold:.3f} chosen on validation")
    m = metrics["test_at_validation_threshold"]
    print(f"Test: AUC-ROC {m['auc_roc']:.4f}  PR-AUC {m['pr_auc']:.4f}  F1 {m['f1']:.3f}  "
          f"precision {m['precision']:.3f}  recall {m['recall']:.3f}")
    for name, auc in metrics.get("test_auc_by_negative_label", {}).items():
        print(f"  {name:32s} AUC {auc:.4f}")
    if missing:
        print(f"Note: {missing} labeled light curves had no label details and are left out of the SNR/transit tables")

    columns = ["dip_snr", "n_transits_covered", "depth_ppm_measured"]
    if test_meta is not None:
        columns += ["tmag", "real_fraction"]
    tables = {}
    for column in columns:
        subset = df if column in ("tmag", "real_fraction") else df[df.label != "non_transit"]
        tables[column] = breakdown(subset.dropna(subset=[column]), column, threshold)
        print_table(TITLES[column], tables[column])

    # Planets vs eclipsing binaries within each SNR bin: is the hard case harder for weak signals?
    print("\nPlanets vs eclipsing binaries, AUC by dip SNR (both classes from the same SNR bin)")
    edges, names = BINS["dip_snr"]
    pe = df[df.label.isin(["planet", "eclipsing_binary"])].dropna(subset=["dip_snr"]).copy()
    pe["bin"] = pd.cut(pe.dip_snr, edges, labels=names, right=False)
    auc_rows = []
    for name, part in pe.groupby("bin", observed=False):
        n_p, n_e = (part.label == "planet").sum(), (part.label == "eclipsing_binary").sum()
        auc = roc_auc_score(part.label == "planet", part.score) if n_p and n_e else float("nan")
        auc_rows.append({"bin": name, "planets": n_p, "ebs": n_e, "auc": auc})
        print(f"  SNR {name:7s} planets {n_p:4d}  EBs {n_e:4d}  AUC {auc:.3f}" if n_p and n_e
              else f"  SNR {name:7s} planets {n_p:4d}  EBs {n_e:4d}  (not enough of both)")

    pd.concat([table.assign(factor=column) for column, table in tables.items()], ignore_index=True) \
        .to_csv(out / f"breakdown{suffix}.csv", index=False)
    pd.DataFrame(auc_rows).to_csv(out / f"planet_vs_eb_by_snr{suffix}.csv", index=False)
    df.to_csv(out / f"test_scores_with_details{suffix}.csv", index=False)

    colors = {"planet": "tab:green", "eclipsing_binary": "tab:blue", "false_positive": "tab:orange",
              "non_transit": "tab:gray"}
    fig, axes = plt.subplots(1, len(tables), figsize=(4.2 * len(tables), 3.8))
    for ax, (column, table) in zip(np.atleast_1d(axes), tables.items()):
        names = BINS[column][1]
        for label, group in table.groupby("label"):
            x = [names.index(str(b)) for b in group.bin]
            ax.plot(x, group.flagged, marker="o", color=colors.get(label), label=label)
        ax.set_xticks(range(len(names)), names, rotation=45)
        ax.set_title(TITLES[column], fontsize=9)
        ax.set_ylim(0, 1)
        ax.set_ylabel("flagged as planet")
    fig.legend(*np.atleast_1d(axes)[-1].get_legend_handles_labels(), loc="upper center",
               ncol=4, fontsize=8, frameon=False)
    fig.tight_layout(rect=(0, 0, 1, 0.9))
    fig.savefig(out / f"breakdown{suffix}.png", dpi=130)
    plt.close(fig)
    print(f"\nSaved breakdown{suffix}.csv, planet_vs_eb_by_snr{suffix}.csv, "
          f"test_scores_with_details{suffix}.csv and breakdown{suffix}.png to {out}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
