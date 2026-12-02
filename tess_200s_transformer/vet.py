"""Vet the new candidates from candidates.py the way Salinas et al. (2025, Section 6) did.

For each star in candidates.csv, its flagged sectors are downloaded from MAST and:
  multi-transit (two or more transits in a sector): BLS, the 1.8 Jupiter-radius cut, then DAVE's
      model-shift (secondary eclipse, odd/even, transit shape) and difference-image centroid tests
      on every such sector; a failure in any sector rejects the star.
  single-transit: the deepest single dip, the radius cut, a centroid source check, the Gaia DR3
      RV-error cut (2 km/s), and a search of the star's other sectors for more dips.
Stars that pass get a review page for the final human check. See planetfinder/vetting.py and
planetfinder/dave/ for the details and for where this differs from the paper.

Outputs in --output-dir (default: <search-dir>/vetting):
    vetting.csv           one row per star: track, period, depth, radius, test results, status
    vetting_sectors.csv   DAVE results per star and sector (multi-transit track)
    vetting_summary.txt   how many stars each step removed
    review/<tic>.png      review pages for the stars that passed
    stars/<tic>.json      per-star results; finished stars are skipped on a rerun

Example:
    python vet.py --search-dir search/run1
"""
from __future__ import annotations

import argparse
import json
import os
import sys
import time
from concurrent.futures import ProcessPoolExecutor, as_completed
from pathlib import Path

import numpy as np
import pandas as pd


def log(message: str) -> None:
    print(message, flush=True)


def vet_and_save(tic: int, flagged: list[int], observed: list[int], star: dict, out_dir: str,
                 with_pixels: bool) -> dict:
    """Worker: vet one star, write its JSON and, if it passed, its review page."""
    from planetfinder.review import review_page
    from planetfinder.vetting import to_json, vet_star

    out = Path(out_dir)
    result, plot = vet_star(tic, flagged, observed, star, with_pixels=with_pixels)
    (out / "review" / f"{tic}.png").unlink(missing_ok=True)
    if result["status"] == "pass":
        try:
            review_page(result, plot, out / "review" / f"{tic}.png")
        except Exception as exc:
            result["review_page_error"] = f"{type(exc).__name__}: {exc}"
    (out / "stars" / f"{tic}.json").write_text(to_json(result))
    return {"tic_id": tic, "status": result["status"], "track": result["track"]}


def run(tics: list[int], candidates: pd.DataFrame, stellar: pd.DataFrame, observed: pd.Series,
        out: Path, args) -> None:
    jobs = []
    for tic in tics:
        flagged = [int(s) for s in str(candidates.loc[tic, "flagged_sectors"]).split(",") if s.strip()]
        star = stellar.loc[tic].to_dict() if tic in stellar.index else {}
        jobs.append((tic, flagged, [int(s) for s in observed.get(tic, flagged)], star, str(out),
                     not args.no_pixels))
    start, finished, passed = time.time(), 0, 0
    with ProcessPoolExecutor(max_workers=args.workers) as pool:
        futures = [pool.submit(vet_and_save, *job) for job in jobs]
        for future in as_completed(futures):
            try:
                passed += future.result()["status"] == "pass"
            except Exception as exc:
                log(f"  worker error: {type(exc).__name__}: {exc}")
            finished += 1
            if finished % 25 == 0 or finished == len(jobs):
                rate = finished / (time.time() - start)
                log(f"  vetted {finished:,}/{len(jobs):,}, passed {passed:,} "
                    f"({rate * 60:.0f} stars/min, about {(len(jobs) - finished) / rate / 60:.0f} min left)")


def step_of(row) -> str:
    """Which vetting step removed a star, for the summary."""
    reason = str(row.reason or "")
    if row.status == "error":
        return "error (see the reason column)"
    if row.status == "pass":
        return f"passed ({row.track}-transit)"
    if reason.startswith("PHOTOMETRY_TOO_NOISY"):
        return "photometry too noisy (star too faint)"
    if "DEPTH_ABOVE" in reason:
        return "depth above 50%"
    if reason.startswith("NO_DIP"):
        return "no dip at SNR >= 7 in the flagged sectors"
    if "RADIUS" in reason:
        return f"radius above 1.8 RJ ({row.track}-transit)"
    if "NO_PRIMARY" in reason:
        return "multi: no transit left after removing gap-cut transits"
    if row.track == "single":
        if "EDGE" in reason:
            return "single: dip at a data gap or sector edge"
        if "SOURCE_OFFSET" in reason:
            return "single: dip not on the target (centroid)"
        return "single: Gaia DR3 RV error above 2 km/s"
    parts = []
    if any(k in reason for k in ("SIG_PRI_OVER", "SIG_PRI_MINUS", "SINUSOIDAL", "INDIV_DEPTHS")):
        parts.append("not transit-like")
    if "SIG_SEC" in reason:
        parts.append("secondary eclipse")
    if "ODD_EVEN" in reason:
        parts.append("odd/even")
    if "CENTROID" in reason:
        parts.append("centroid offset")
    return "multi: DAVE " + " + ".join(parts) if parts else "multi: DAVE (other)"


def summarize(out: Path) -> pd.DataFrame:
    rows, sectors = [], []
    for path in sorted((out / "stars").glob("*.json")):
        result = json.loads(path.read_text())
        for sector_result in result.pop("sector_results", None) or []:
            sectors.append({"tic_id": result["tic_id"], **sector_result})
        rows.append(result)
    table = pd.DataFrame(rows)
    if not len(table):
        return table
    table["removed_by"] = table.apply(step_of, axis=1)
    table["status_order"] = table.status.map({"pass": 0, "fail": 1, "error": 2})
    table = table.sort_values(["status_order", "track", "bls_snr" if "bls_snr" in table else "tic_id"],
                              ascending=[True, True, False]).drop(columns="status_order")
    table.to_csv(out / "vetting.csv", index=False)
    pd.DataFrame(sectors).to_csv(out / "vetting_sectors.csv", index=False)

    lines = [f"Vetted {len(table):,} stars", ""]
    for track in ("multi", "single", "none"):
        lines.append(f"  {track + '-transit' if track != 'none' else 'no clear dip':16s} {int((table.track == track).sum()):6,}")
    lines += ["", "Result:"]
    for step, n in table.removed_by.value_counts().items():
        lines.append(f"  {step:52s} {n:6,}")
    lines += ["", f"Review pages for the {int((table.status == 'pass').sum()):,} stars that passed: {out / 'review'}"]
    (out / "vetting_summary.txt").write_text("\n".join(lines) + "\n")
    for line in lines:
        log(line)
    return table


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--search-dir", required=True, help="output folder of search.py and candidates.py")
    parser.add_argument("--output-dir", default=None, help="default: <search-dir>/vetting")
    parser.add_argument("--workers", type=int, default=4 * (os.cpu_count() or 1),
                        help="stars vetted in parallel (downloads overlap with computation)")
    parser.add_argument("--tics", type=int, nargs="*", default=None, help="vet only these TIC IDs")
    parser.add_argument("--min-flagged-sectors", type=int, default=1)
    parser.add_argument("--max-stars", type=int, default=None, help="vet at most this many (in candidates.csv order)")
    parser.add_argument("--no-pixels", action="store_true", help="skip the pixel-level centroid test")
    parser.add_argument("--redo", action="store_true", help="re-vet stars that already have results")
    parser.add_argument("--redo-passed", action="store_true",
                        help="re-vet only the stars that passed, e.g. after a fix that mainly removes false passes")
    args = parser.parse_args()

    search = Path(args.search_dir)
    out = Path(args.output_dir) if args.output_dir else search / "vetting"
    (out / "stars").mkdir(parents=True, exist_ok=True)
    (out / "review").mkdir(exist_ok=True)

    candidates = pd.read_csv(search / "candidates.csv", index_col="tic_id")
    candidates = candidates[candidates.n_flagged_sectors >= args.min_flagged_sectors]
    if args.tics:
        candidates = candidates[candidates.index.isin(args.tics)]
    if args.max_stars:
        candidates = candidates.head(args.max_stars)
    from planetfinder.vetting import add_gaia_parameters, stellar_parameters
    stellar_file = out / "stellar.csv"
    stellar = pd.read_csv(stellar_file, index_col="tic_id", dtype={"GAIA": str, "gaia_dr3_source": str}) \
        if stellar_file.exists() else pd.DataFrame()
    if len(stellar) and "gaia_checked" not in stellar:      # cache from before gaia_checked existed
        stellar["gaia_checked"] = stellar.get("gaia_rv_error", pd.Series(np.nan, index=stellar.index)).notna()
    missing = [int(t) for t in candidates.index if int(t) not in stellar.index]
    if missing:
        # TIC only here; Gaia DR3 is slow and only matters for stars that pass (see below).
        log(f"Looking up TIC stellar parameters for {len(missing):,} stars")
        stellar = pd.concat([stellar, stellar_parameters(missing, log=log, with_gaia=False)])
        stellar = stellar[~stellar.index.duplicated(keep="last")]
        stellar.to_csv(stellar_file)

    done = {int(p.stem) for p in (out / "stars").glob("*.json")}
    passed_before = set()
    if args.redo_passed:
        passed_before = {t for t in done if json.loads((out / "stars" / f"{t}.json").read_text()).get("status") == "pass"}
    todo = [int(t) for t in candidates.index if args.redo or int(t) not in done or int(t) in passed_before]
    log(f"{len(candidates):,} candidates; {len(candidates) - len(todo):,} already vetted; {len(todo):,} to go")
    if todo:
        scores = pd.concat([pd.read_parquet(p, columns=["tic_id", "sector"])
                            for p in sorted((search / "scores").glob("*.parquet"))], ignore_index=True)
        observed = scores[scores.tic_id.isin(todo)].groupby("tic_id").sector.apply(lambda s: sorted(set(s)))
        run(todo, candidates, stellar, observed, out, args)

    # Gaia DR3 can only remove a star (the RV-error cut for single transits, and the radius cut for
    # stars with no TIC radius), so it is looked up only for stars that passed and need it, and
    # those are re-vetted with it.
    results = {int(p.stem): json.loads(p.read_text()) for p in (out / "stars").glob("*.json")}
    need = [t for t, r in results.items()
            if t in candidates.index and r.get("status") == "pass"
            and (r.get("track") == "single" or r.get("rp_rj") is None)
            and not bool(stellar.at[t, "gaia_checked"])]
    if need:
        log(f"Looking up Gaia DR3 for the {len(need):,} passing stars that need it")
        subset = add_gaia_parameters(stellar.loc[need].copy(), log=log)
        for column in subset.columns:
            stellar.loc[need, column] = subset[column]
        stellar.to_csv(stellar_file)
        revet = [t for t in need if bool(stellar.at[t, "gaia_checked"])]
        if revet:
            log(f"Re-vetting {len(revet):,} stars with their Gaia data")
            run(revet, candidates, stellar, pd.Series(dtype=object), out, args)
        if len(revet) < len(need):
            log(f"  {len(need) - len(revet):,} stars still lack Gaia data; rerun later to retry them")

    summarize(out)
    log(f"Wrote {out / 'vetting.csv'}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
