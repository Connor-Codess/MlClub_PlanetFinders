"""Add eclipsing-binary labels to the 200 s label set, using the TESS-EBs catalog (Prsa et al. 2022).

Each catalog EB gets two ephemerides, primary and secondary eclipse, and is checked in every
sector 56-81 exactly like the planets: an eclipse must land on good cadences, be well timed, and
show a measurable dip. Requires tess_200s_labels.py in the same folder and reuses its functions.

Outputs (in labels_200s/):
    eb_labels_sXXXX.parquet, eb_labels_all.parquet   every EB light curve checked, with reasons
    eb_ephemerides.parquet                          the ephemerides used
    catalog_tics.parquet                            updated to also exclude EB stars from negatives
    labels_clean_all_classes.parquet                planet + false_positive + eclipsing_binary, cleaned

Usage:
    python tess_200s_eb_labels.py                     # all sectors 56-81
    python tess_200s_eb_labels.py 74 --max-tics 300   # quick test, written to labels_200s/eb_test/
"""
import argparse
import multiprocessing as mp
import time
from concurrent.futures import ProcessPoolExecutor

import numpy as np
import pandas as pd

from tess_200s_labels import OUT_DIR, PROCESSES, SECTORS, log, run_sector

TESS_EBS_URL = "https://archive.stsci.edu/hlsps/tess-ebs/hlsp_tess-ebs_tess_lcf-ffi_s0001-s0026_tess_v1.0_cat.csv"
CLEAN_MIN_SNR = 5.0
CLEAN_DEPTH_RATIO = {"planet": (0.5, 2.0), "false_positive": (0.5, 2.0), "eclipsing_binary": (0.33, 3.0)}
MAX_WIDTH_PHASE = 0.5


def load_eb_ephemerides():
    """One row per eclipse (primary and, where measured, secondary) per catalog signal."""
    eb = pd.read_csv(TESS_EBS_URL)
    period = eb["period"]
    prim_pos = eb["prim_pos_pf"].combine_first(eb["prim_pos_2g"])
    sec_pos = eb["sec_pos_pf"].combine_first(eb["sec_pos_2g"])
    signal = eb["tess_id"].astype(str) + "." + eb["signal_id"].astype(str)

    def eclipse(kind, epoch, width, depth):
        return pd.DataFrame({
            "tic_id": eb["tess_id"].astype("int64"),
            "source": "TESS-EBs " + signal + " " + kind,
            "cls": "eclipsing_binary",
            "period": period,
            "period_err": eb["period_uncert"],
            "epoch_btjd": epoch,                     # catalog bjd0 is already BJD - 2457000
            "epoch_err": eb["bjd0_uncert"],
            "duration_days": width * period,
            "depth_ppm": depth * 1e6,
            "width_phase": width,
        })

    primary = eclipse("primary", eb["bjd0"],
                      eb["prim_width_pf"].combine_first(eb["prim_width_2g"]),
                      eb["prim_depth_pf"].combine_first(eb["prim_depth_2g"]))
    secondary = eclipse("secondary", eb["bjd0"] + ((sec_pos - prim_pos) % 1.0) * period,
                        eb["sec_width_pf"].combine_first(eb["sec_width_2g"]),
                        eb["sec_depth_pf"].combine_first(eb["sec_depth_2g"]))

    eph = pd.concat([primary, secondary], ignore_index=True)
    usable = ((eph.period > 0) & eph.epoch_btjd.notna() & (eph.duration_days > 0)
              & (eph.width_phase < MAX_WIDTH_PHASE) & (eph.depth_ppm > 0))
    eph = eph[usable].drop(columns="width_phase").copy()
    eph["timing_err_known"] = eph.period_err.notna() & eph.epoch_err.notna()
    eph[["period_err", "epoch_err"]] = eph[["period_err", "epoch_err"]].abs().fillna(0.0)

    log(f"TESS-EBs signals: {len(eb):,} on {eb.tess_id.nunique():,} stars; "
        f"usable eclipses: {len(eph):,} on {eph.tic_id.nunique():,} stars")
    return eph, eb["tess_id"].astype("int64").unique()


def clean(df):
    """Keep labeled rows with a significant dip whose depth matches the catalog.

    EB catalog depths come from phase-folded fits and are rougher than planet depths,
    so EBs get a wider allowed depth ratio.
    """
    df = df[df.label.notna()].copy()
    ratio = df.depth_ppm_measured / df.depth_ppm_catalog
    low = df.label.map(lambda c: CLEAN_DEPTH_RATIO[c][0])
    high = df.label.map(lambda c: CLEAN_DEPTH_RATIO[c][1])
    keep = (df.dip_snr >= CLEAN_MIN_SNR) & (ratio >= low) & (ratio <= high)
    return df[keep]


def merge_classes(planet_fp, eb):
    """Combine cleaned labels. Planet plus EB on the same light curve is dropped as ambiguous;
    a TOI false positive that is also a catalog EB becomes eclipsing_binary."""
    combined = pd.concat([planet_fp, eb], ignore_index=True)
    labels = combined.groupby(["tic_id", "sector"]).label.agg(lambda s: frozenset(s))

    def resolve(classes):
        if len(classes) == 1:
            return next(iter(classes))
        if "planet" in classes:
            return None
        return "eclipsing_binary"

    resolved = labels.map(resolve).rename("final_label").reset_index()
    out = combined.merge(resolved, on=["tic_id", "sector"])
    out = out[out.final_label.notna() & (out.label == out.final_label)]
    out = out.sort_values("dip_snr", ascending=False).drop_duplicates(["tic_id", "sector"])
    n_dropped = int(resolved.final_label.isna().sum())
    return out.drop(columns="final_label")[["tic_id", "sector", "label", "source"]], n_dropped


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("sectors", nargs="*", type=int, help="sectors to label (default: 56-81)")
    parser.add_argument("--max-tics", type=int, default=None, help="random subset of EB stars, for testing")
    args = parser.parse_args()

    test_mode = args.max_tics is not None
    out_dir = OUT_DIR / "eb_test" if test_mode else OUT_DIR
    out_dir.mkdir(parents=True, exist_ok=True)

    eph, eb_tics = load_eb_ephemerides()
    eph.to_parquet(out_dir / "eb_ephemerides.parquet", index=False)

    if not test_mode:
        tics_path = OUT_DIR / "catalog_tics.parquet"
        existing = pd.read_parquet(tics_path).tic_id if tics_path.exists() else pd.Series(dtype="int64")
        merged = pd.DataFrame({"tic_id": pd.concat([existing, pd.Series(eb_tics)]).unique()})
        merged.to_parquet(tics_path, index=False)
        log(f"catalog_tics.parquet now excludes {len(merged):,} stars (added {len(merged) - existing.nunique():,})")

    eph_by_tic = {int(tic): g.drop(columns="tic_id").to_dict("records") for tic, g in eph.groupby("tic_id")}
    if test_mode:
        rng = np.random.default_rng(0)
        keep = rng.choice(list(eph_by_tic), size=min(args.max_tics, len(eph_by_tic)), replace=False)
        eph_by_tic = {int(t): eph_by_tic[int(t)] for t in keep}

    sectors = args.sectors or list(SECTORS)
    with ProcessPoolExecutor(max_workers=PROCESSES, mp_context=mp.get_context("spawn")) as executor:
        for sector in sectors:
            out_path = out_dir / f"eb_labels_s{sector:04d}.parquet"
            if out_path.exists() and not test_mode:
                previous = pd.read_parquet(out_path, columns=["reason"])
                if not previous.reason.str.startswith("error").any():
                    log(f"Sector {sector}: already labeled, skipping")
                    continue
            start = time.time()
            df = run_sector(sector, eph_by_tic, executor)
            if df.empty:
                log(f"Sector {sector}: no catalog EBs observed")
                continue
            df.to_parquet(out_path, index=False)
            counts = df.label.fillna("unlabeled").value_counts().to_dict()
            n_errors = int(df.reason.str.startswith("error").sum())
            log(f"Sector {sector}: {len(df):,} EB light curves, {counts}, {n_errors} errors, "
                f"{(time.time() - start) / 60:.1f} min")

    files = sorted(out_dir.glob("eb_labels_s*.parquet"))
    if not files:
        return
    eb_all = pd.concat([pd.read_parquet(p) for p in files], ignore_index=True)
    eb_all.to_parquet(out_dir / "eb_labels_all.parquet", index=False)
    log("EB overall: " + str(eb_all.label.fillna("unlabeled").value_counts().to_dict()))
    log("EB reasons: " + str(eb_all.reason.str.split(":").str[0].value_counts().to_dict()))

    planet_path = OUT_DIR / "labels_all.parquet"
    if test_mode or not planet_path.exists():
        eb_clean = clean(eb_all)
        log(f"EB labels passing the clean rule: {len(eb_clean):,} light curves on "
            f"{eb_clean.tic_id.nunique():,} stars")
        return

    final, n_dropped = merge_classes(clean(pd.read_parquet(planet_path)), clean(eb_all))
    final.to_parquet(OUT_DIR / "labels_clean_all_classes.parquet", index=False)
    log(f"Dropped {n_dropped} light curves labeled both planet and EB")
    log("Final clean labels: " + str(final.label.value_counts().to_dict()))
    log("Unique stars: " + str(final.groupby("label").tic_id.nunique().to_dict()))


if __name__ == "__main__":
    main()
