"""Turn search scores into a ranked list of new planet candidates.

1. Mark known objects (ExoFOP TOIs of any disposition, NASA Exoplanet Archive confirmed planets,
   TESS-EBs eclipsing binaries); they are not new candidates.
2. Re-score promising light curves of unknown stars from the original MAST files (--checkpoint), so
   the final scores use exactly the training-time input (see planetfinder/mast.py for why).
3. Combine each star's sectors: highest score, and in how many sectors it scored above the
   threshold. A signal seen in several sectors is far more convincing than one seen once.
4. Check the remaining stars against more catalogs (planetfinder/crossmatch.py): ExoFOP CTOIs,
   Kepler KOIs and EBs, TESS Ten Thousand EBs, Gaia DR3 EBs, VSX and ASAS-SN variables, Planet
   Hunters TESS, and SIMBAD. Matches go to known_elsewhere.csv instead of candidates.csv.
5. Rank, write candidates.csv, and plot the top candidates' light curves.

Example:
    python candidates.py --search-dir search/run1 --run-dir runs/run1 --checkpoint runs/run1/best.pt
"""
from __future__ import annotations

import argparse
import json
import sys
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import matplotlib
import numpy as np
import pandas as pd
import pyarrow.parquet as pq
import torch

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

from planetfinder.crossmatch import POSITION_CATALOGS, VIZIER_ID_CATALOGS, crossmatch  # noqa: E402
from planetfinder.inference import amp_dtype, get_device, load_model  # noqa: E402
from planetfinder.mast import fetch_arrays  # noqa: E402
from planetfinder.preprocess import DataQualityError, preprocess  # noqa: E402
from search import TRAIN_DATASET, score_array, training_length  # noqa: E402

TOI_URL = "https://exofop.ipac.caltech.edu/tess/download_toi.php?sort=toi&output=csv"
PSCOMP_URL = ("https://exoplanetarchive.ipac.caltech.edu/TAP/sync?query="
              "select+tic_id+from+pscomppars+where+tran_flag=1+and+tic_id+is+not+null&format=csv")
TESS_EBS_URL = "https://archive.stsci.edu/hlsps/tess-ebs/hlsp_tess-ebs_tess_lcf-ffi_s0001-s0026_tess_v1.0_cat.csv"


def log(message: str) -> None:
    print(message, flush=True)


def known_objects() -> dict[str, set[int]]:
    """TIC IDs of known planets, TOIs and eclipsing binaries. Empty sets if a catalog is unreachable."""
    known = {}
    try:
        toi = pd.read_csv(TOI_URL, usecols=["TIC ID", "TFOPWG Disposition"])
        known["toi"] = set(toi["TIC ID"].astype("int64"))
        known["confirmed_toi"] = set(toi.loc[toi["TFOPWG Disposition"].isin(["CP", "KP"]), "TIC ID"].astype("int64"))
    except Exception as exc:
        log(f"Warning: could not download the TOI catalog ({exc})")
        known["toi"], known["confirmed_toi"] = set(), set()
    try:
        ps = pd.read_csv(PSCOMP_URL)
        known["confirmed_planet"] = set(ps["tic_id"].str.replace("TIC", "", regex=False).str.strip().astype("int64"))
    except Exception as exc:
        log(f"Warning: could not download the confirmed-planet table ({exc})")
        known["confirmed_planet"] = set()
    try:
        known["eclipsing_binary"] = set(pd.read_csv(TESS_EBS_URL, usecols=["tess_id"])["tess_id"].astype("int64"))
    except Exception as exc:
        log(f"Warning: could not download the TESS-EBs catalog ({exc})")
        known["eclipsing_binary"] = set()
    return known


def exact_rescore(rows: pd.DataFrame, checkpoint: Path, length: int, batch_size: int, threads: int,
                  keep_arrays: int) -> tuple[pd.DataFrame, dict]:
    """Score light curves from the original MAST files. Returns scores and the arrays of the top ones."""
    device = get_device()
    model, _, _ = load_model(checkpoint, device)
    dtype = amp_dtype(device)

    def load(pair):
        tic, sector = pair
        try:
            x, n_real, _ = preprocess(fetch_arrays(tic, sector), length)
            return tic, sector, x, n_real, None
        except DataQualityError as exc:
            return tic, sector, None, 0, str(exc)
        except Exception as exc:
            return tic, sector, None, 0, f"{type(exc).__name__}: {exc}"

    pairs = list(zip(rows.tic_id.astype(int), rows.sector.astype(int)))
    out, arrays, chunk = [], {}, 512
    with ThreadPoolExecutor(max_workers=threads) as pool:
        for start in range(0, len(pairs), chunk):
            loaded = list(pool.map(load, pairs[start:start + chunk]))
            ok = [r for r in loaded if r[2] is not None]
            if ok:
                scores = score_array(model, np.stack([r[2] for r in ok]), device, dtype, batch_size)
                for (tic, sector, x, n_real, _), s in zip(ok, scores):
                    out.append((tic, sector, float(s), n_real, None))
                    arrays[(tic, sector)] = (x, n_real, float(s))
                if len(arrays) > keep_arrays:
                    best = sorted(arrays, key=lambda k: -arrays[k][2])[:keep_arrays]
                    arrays = {k: arrays[k] for k in best}
            out.extend((tic, sector, np.nan, 0, err) for tic, sector, x, _, err in loaded if x is None)
            log(f"  re-scored {min(start + chunk, len(pairs)):,}/{len(pairs):,} from original MAST files")
    return pd.DataFrame(out, columns=["tic_id", "sector", "exact_score", "n_real_exact", "error"]), arrays


def plot_candidate(tic: int, sector: int, x: np.ndarray, n_real: int, score: float, tmag: float, out: Path) -> None:
    fig, axes = plt.subplots(3, 1, figsize=(11, 6), sharex=True)
    for ax, series, name in zip(axes, x, ("flux", "centroid", "background")):
        ax.plot(np.asarray(series, dtype=np.float32)[:n_real], lw=0.4, color="black")
        ax.set_ylabel(name)
    axes[-1].set_xlabel("cadence (200 s), gaps removed")
    axes[0].set_title(f"TIC {tic}  sector {sector}  score {score:.3f}  Tmag {tmag:.2f}")
    fig.tight_layout()
    fig.savefig(out / f"TIC{tic}_s{sector:04d}.png", dpi=120)
    plt.close(fig)


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--search-dir", required=True, help="output folder of search.py")
    parser.add_argument("--run-dir", default=None, help="training folder; its metrics.json supplies the threshold")
    parser.add_argument("--checkpoint", default=None,
                        help="model to re-score promising light curves from the original MAST files (recommended)")
    parser.add_argument("--threshold", type=float, default=None, help="default: validation threshold, else 0.5")
    parser.add_argument("--screen-margin", type=float, default=0.1,
                        help="re-score light curves whose search score is at least threshold minus this")
    parser.add_argument("--max-exact", type=int, default=50_000, help="re-score at most this many light curves")
    parser.add_argument("--length", type=int, default=None, help="override the training length")
    parser.add_argument("--batch-size", type=int, default=128)
    parser.add_argument("--threads", type=int, default=32, help="parallel downloads from MAST")
    parser.add_argument("--plots", type=int, default=50, help="plot this many top candidates")
    parser.add_argument("--skip-crossmatch", action="store_true", help="skip the extra catalog checks")
    parser.add_argument("--same-star-arcsec", type=float, default=5.0,
                        help="position match radius that counts as the same star")
    parser.add_argument("--neighbor-arcsec", type=float, default=42.0,
                        help="flag known eclipsing binaries within this radius (about two TESS pixels) as possible blends")
    parser.add_argument("--exclude-all-variables", action="store_true",
                        help="also exclude stars listed as rotating or pulsating variables (default: only "
                             "eclipsing, ellipsoidal, spectroscopic-binary or planet types are excluded)")
    parser.add_argument("--cache-dir", default="hf_cache")
    args = parser.parse_args()

    search = Path(args.search_dir)
    threshold = args.threshold
    stem = Path(args.checkpoint).stem if args.checkpoint else "best"
    metrics_file = Path(args.run_dir or ".") / ("metrics.json" if stem == "best" else f"metrics_{stem}.json")
    if threshold is None and args.run_dir and metrics_file.exists():
        threshold = json.loads(metrics_file.read_text())["validation_threshold"]
    threshold = 0.5 if threshold is None else threshold

    scores = pd.concat([pd.read_parquet(p) for p in sorted((search / "scores").glob("*.parquet"))],
                       ignore_index=True)
    log(f"{len(scores):,} light curves on {scores.tic_id.nunique():,} stars; threshold {threshold:.3f}; "
        f"{(scores.score >= threshold).mean():.2%} of light curves above it in the search pass")

    known = known_objects()
    all_known = set().union(*known.values())
    scores["known"] = scores.tic_id.isin(list(all_known))

    arrays = {}
    if args.checkpoint:
        screen = scores[~scores.known & (scores.score >= threshold - args.screen_margin)]
        screen = screen.sort_values("score", ascending=False).head(args.max_exact)
        log(f"Re-scoring {len(screen):,} light curves of unknown stars from the original MAST files")
        length = args.length or training_length(TRAIN_DATASET, args.cache_dir)
        exact, arrays = exact_rescore(screen, Path(args.checkpoint), length, args.batch_size, args.threads,
                                      keep_arrays=args.plots * 3)
        exact.to_csv(search / "exact_scores.csv", index=False)
        scores = scores.merge(exact[["tic_id", "sector", "exact_score"]], on=["tic_id", "sector"], how="left")
        changed = scores.dropna(subset=["exact_score"])
        if len(changed):
            log(f"  search vs exact score: mean |difference| {np.abs(changed.score - changed.exact_score).mean():.4f}, "
                f"max {np.abs(changed.score - changed.exact_score).max():.4f}")
        # Unknown stars count only exactly re-scored light curves; known stars keep search scores.
        scores["final_score"] = np.where(scores.known, scores.score, scores.exact_score.fillna(0.0))
    else:
        log("No --checkpoint: ranking uses search scores (approximate centroid input; see planetfinder/mast.py)")
        scores["final_score"] = scores.score

    flagged = scores[scores.final_score >= threshold]
    stars = scores.groupby("tic_id").agg(tmag=("tmag", "first"), n_sectors=("sector", "nunique"),
                                         max_score=("final_score", "max"), mean_score=("final_score", "mean"))
    stars["n_flagged_sectors"] = flagged.groupby("tic_id").sector.nunique().reindex(stars.index, fill_value=0)
    stars["flagged_sectors"] = flagged.groupby("tic_id").sector.apply(
        lambda s: ",".join(map(str, sorted(s)))).reindex(stars.index, fill_value="")
    for name, tics in known.items():
        stars[f"known_{name}"] = stars.index.isin(list(tics))
    stars["known"] = stars.index.isin(list(all_known))

    candidates = stars[~stars.known & (stars.n_flagged_sectors > 0)].sort_values(
        ["n_flagged_sectors", "max_score"], ascending=False)
    candidates = candidates.drop(columns=[c for c in candidates.columns if c.startswith("known")])
    log(f"Flagged stars not in the TOI, confirmed-planet or TESS-EBs catalogs: {len(candidates):,}")

    if not args.skip_crossmatch and len(candidates):
        log("Checking them against more catalogs (CTOIs, KOIs, EB and variable-star catalogs, SIMBAD)")
        result = crossmatch(candidates.index.tolist(), args.same_star_arcsec, args.neighbor_arcsec,
                            exclude_all_variables=args.exclude_all_variables, log=log)
        summary = [f"Catalogs checked ({len(candidates):,} stars):"]
        names = {**{k: v[2] for k, v in VIZIER_ID_CATALOGS.items()}, **{k: v[1] for k, v in POSITION_CATALOGS.items()},
                 "ctoi": "ExoFOP CTOIs (incl. Planet Hunters TESS)", "kepler_koi": "Kepler Objects of Interest",
                 "simbad": "SIMBAD (binary or planet types)"}
        for key, n in result.checked.items():
            summary.append(f"  {names.get(key, key):48s} {n:6,} matches")
        for key, reason in result.failed.items():
            summary.append(f"  {names.get(key, key):48s} NOT CHECKED: {reason[:120]}")
        for line in summary:
            log(line)
        (search / "crossmatch_summary.txt").write_text("\n".join(summary) + "\n")
        table = result.table.set_index("tic_id")
        candidates = candidates.join(table, how="left")
        elsewhere = candidates[candidates.known_elsewhere.fillna(False).astype(bool)]
        elsewhere.to_csv(search / "known_elsewhere.csv")
        candidates = candidates[~candidates.known_elsewhere.fillna(False).astype(bool)]
        log(f"Known in other catalogs: {len(elsewhere):,} (known_elsewhere.csv); "
            f"within {args.neighbor_arcsec:.0f}\" of a known EB (possible blend, kept): "
            f"{int(candidates.near_known_variable.fillna(False).astype(bool).sum()):,}")

    candidates.to_csv(search / "candidates.csv")
    log(f"New candidates: {len(candidates):,}; flagged in 2+ sectors: {(candidates.n_flagged_sectors >= 2).sum():,}")

    planets = stars[stars.known_confirmed_planet | stars.known_confirmed_toi]
    if len(planets):
        log(f"Sanity check: {(planets.n_flagged_sectors > 0).mean():.1%} of {len(planets):,} known planet hosts were "
            "flagged in at least one sector (not every planet transits in every sector)")

    if args.plots:
        plot_dir = search / "candidate_plots"
        plot_dir.mkdir(exist_ok=True)
        tmag = scores.drop_duplicates("tic_id").set_index("tic_id").tmag
        targets = set(candidates.index[: args.plots])
        drawn = 0
        if arrays:
            for (tic, sector), (x, n_real, s) in sorted(arrays.items(), key=lambda kv: -kv[1][2]):
                if tic in targets and drawn < args.plots:
                    plot_candidate(tic, sector, x, n_real, s, float(tmag.get(tic, np.nan)), plot_dir)
                    drawn += 1
        else:
            top_files = sorted((search / "top").glob("*.parquet"))
            if top_files:
                top = pd.concat([pq.read_table(p).to_pandas() for p in top_files], ignore_index=True)
                top = top[top.tic_id.isin(targets)].sort_values("score", ascending=False).head(args.plots)
                for _, row in top.iterrows():
                    x = np.stack([np.asarray(row[c], dtype=np.float16) for c in ("flux", "centroid", "background")])
                    plot_candidate(int(row.tic_id), int(row.sector), x, int(row.n_real), float(row.score),
                                   float(row.tmag), plot_dir)
                    drawn += 1
        log(f"Plotted {drawn} light curves to {plot_dir}")
    log(f"Wrote {search / 'candidates.csv'}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
