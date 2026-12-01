"""Label TESS-SPOC 200 s light curves (sectors 56-81) from the TOI and NASA Exoplanet Archive catalogs.

Each (TIC, sector) light curve is labeled on its own: catalog ephemerides are projected into that
sector, and a row is labeled only if a well-timed transit lands on good cadences and a dip is
measurably present. Everything else is recorded with the reason it was not labeled.

Usage:
    python tess_200s_labels.py                      # all sectors 56-81
    python tess_200s_labels.py 70 71                # only these sectors
    python tess_200s_labels.py 70 --max-tics 50     # quick test on a random subset of catalog stars
"""
import argparse
import io
import multiprocessing as mp
import time
from concurrent.futures import ProcessPoolExecutor, ThreadPoolExecutor, as_completed
from pathlib import Path

import boto3
import numpy as np
import pandas as pd
from astropy.io import fits
from botocore import UNSIGNED
from botocore.config import Config
from botocore.exceptions import ClientError

BUCKET = "stpubdata"
PREFIX = "mast/hlsp/tess-spoc"
OUT_DIR = Path("labels_200s")
SECTORS = range(56, 82)

TOI_URL = "https://exofop.ipac.caltech.edu/tess/download_toi.php?sort=toi&output=csv"
PSCOMP_URL = (
    "https://exoplanetarchive.ipac.caltech.edu/TAP/sync?query="
    "select+pl_name,tic_id,pl_orbper,pl_orbpererr1,pl_tranmid,pl_tranmiderr1,pl_trandur,pl_trandep"
    "+from+pscomppars+where+tran_flag=1+and+tic_id+is+not+null&format=csv"
)

BTJD_OFFSET = 2457000.0
CADENCE_DAYS = 200.0 / 86400.0
MIN_COVERAGE = 0.5      # fraction of expected in-transit cadences that must be good
MAX_SIGMA_FRAC = 0.25   # largest allowed timing uncertainty, as a fraction of the transit duration
MIN_DIP_SNR = 3.0       # minimum significance of the measured dip
PROCESSES = 2
THREADS_PER_PROCESS = 16
CHUNK = 200

_client = None


def s3():
    global _client
    if _client is None:
        _client = boto3.client(
            "s3", region_name="us-east-1",
            config=Config(signature_version=UNSIGNED, max_pool_connections=THREADS_PER_PROCESS * 2,
                          retries={"max_attempts": 10, "mode": "adaptive"}),
        )
    return _client


def log(message):
    print(f"[{time.strftime('%Y-%m-%d %H:%M:%S')}] {message}", flush=True)


def load_catalogs():
    """Return (ephemerides, catalog_tics).

    ephemerides: one row per usable planet or false-positive ephemeris, with class "planet" or
    "false_positive". catalog_tics: every TIC with any TOI or confirmed-planet entry, regardless of
    disposition or ephemeris quality, for excluding stars from the non-transit class.
    """
    toi = pd.read_csv(TOI_URL, dtype={"TOI": str})
    toi_disp = toi["TFOPWG Disposition"].fillna("").str.strip()
    toi_eph = pd.DataFrame({
        "tic_id": toi["TIC ID"].astype("int64"),
        "source": "TOI " + toi["TOI"],
        "cls": np.select([toi_disp.isin(["CP", "KP"]), toi_disp.eq("FP")],
                         ["planet", "false_positive"], default=""),
        "period": toi["Period (days)"],
        "period_err": toi["Period (days) err"],
        "epoch_btjd": toi["Epoch (BJD)"] - BTJD_OFFSET,
        "epoch_err": toi["Epoch (BJD) err"],
        "duration_days": toi["Duration (hours)"] / 24.0,
        "depth_ppm": toi["Depth (ppm)"],
    })

    ps = pd.read_csv(PSCOMP_URL)
    ps_eph = pd.DataFrame({
        "tic_id": ps["tic_id"].str.replace("TIC", "", regex=False).str.strip().astype("int64"),
        "source": ps["pl_name"],
        "cls": "planet",
        "period": ps["pl_orbper"],
        "period_err": ps["pl_orbpererr1"],
        "epoch_btjd": ps["pl_tranmid"] - BTJD_OFFSET,
        "epoch_err": ps["pl_tranmiderr1"],
        "duration_days": ps["pl_trandur"] / 24.0,
        "depth_ppm": ps["pl_trandep"] * 1e4,
    })

    catalog_tics = pd.DataFrame({"tic_id": pd.concat([toi_eph.tic_id, ps_eph.tic_id]).unique()})

    eph = pd.concat([toi_eph, ps_eph], ignore_index=True)
    usable = (eph.cls != "") & (eph.period > 0) & (eph.duration_days > 0) & eph.epoch_btjd.notna()
    eph = eph[usable].copy()
    eph["timing_err_known"] = eph.period_err.notna() & eph.epoch_err.notna()
    eph[["period_err", "epoch_err"]] = eph[["period_err", "epoch_err"]].abs().fillna(0.0)

    log(f"TOI rows: {len(toi):,}; confirmed transiting planets: {len(ps):,}")
    log(f"Usable ephemerides: {(eph.cls == 'planet').sum():,} planet, "
        f"{(eph.cls == 'false_positive').sum():,} false positive, on {eph.tic_id.nunique():,} stars")
    log(f"Catalog stars to exclude from non-transit negatives: {len(catalog_tics):,}")
    return eph, catalog_tics


def lc_key(tic, sector):
    t = f"{tic:016d}"
    return (f"{PREFIX}/s{sector:04d}/target/{t[0:4]}/{t[4:8]}/{t[8:12]}/{t[12:16]}/"
            f"hlsp_tess-spoc_tess_phot_{t}-s{sector:04d}_tess_v1_lc.fits")


def fetch_light_curve(tic, sector):
    """Return (time, flux, quality), or None if TESS-SPOC has no light curve for this star and sector."""
    try:
        body = s3().get_object(Bucket=BUCKET, Key=lc_key(tic, sector))["Body"].read()
    except ClientError as exc:
        if exc.response.get("Error", {}).get("Code") in ("NoSuchKey", "404"):
            return None
        raise
    with fits.open(io.BytesIO(body), memmap=False) as hdul:
        data = hdul["LIGHTCURVE"].data
        return (np.asarray(data["TIME"], dtype=np.float64),
                np.asarray(data["PDCSAP_FLUX"], dtype=np.float64),
                np.asarray(data["QUALITY"], dtype=np.int64))


def measure_dip(t, f, mids, duration):
    """Depth (ppm) and significance of the dip stacked over the given transit times."""
    in_vals, out_vals = [], []
    for mid in mids:
        dt = np.abs(t - mid)
        local_out = f[(dt > 0.75 * duration) & (dt < 2.5 * duration)]
        local_in = f[dt < 0.25 * duration]
        if local_out.size < 5 or local_in.size == 0:
            continue
        baseline = np.median(local_out)
        in_vals.append(local_in / baseline)
        out_vals.append(local_out / baseline)
    if not in_vals:
        return np.nan, np.nan
    in_vals, out_vals = np.concatenate(in_vals), np.concatenate(out_vals)
    depth = 1.0 - np.median(in_vals)
    noise = 1.4826 * np.median(np.abs(out_vals - np.median(out_vals)))
    snr = depth / (noise / np.sqrt(in_vals.size)) if noise > 0 else np.nan
    return depth * 1e6, snr


def evaluate(time_arr, flux, quality, ephemerides):
    """Label one light curve from all ephemerides of its star."""
    good = (quality == 0) & np.isfinite(time_arr) & np.isfinite(flux)
    t, f = time_arr[good], flux[good]
    if t.size == 0:
        return {"label": None, "reason": "no_good_cadences"}

    n_predicted = 0
    results = []
    for eph in ephemerides:
        period, epoch, duration = eph["period"], eph["epoch_btjd"], eph["duration_days"]
        n_expected = max(int(duration / CADENCE_DAYS), 1)
        n_first = int(np.ceil((t.min() - epoch) / period))
        n_last = int(np.floor((t.max() - epoch) / period))
        covered, sigmas = [], []
        for n in range(n_first, n_last + 1):
            n_predicted += 1
            mid = epoch + n * period
            sigma = float(np.hypot(eph["epoch_err"], n * eph["period_err"]))
            n_good = np.count_nonzero(np.abs(t - mid) < duration / 2)
            if n_good >= MIN_COVERAGE * n_expected and sigma < MAX_SIGMA_FRAC * duration:
                covered.append(mid)
                sigmas.append(sigma)
        if covered:
            depth_ppm, snr = measure_dip(t, f, covered, duration)
            results.append({
                "cls": eph["cls"], "source": eph["source"], "n_transits_covered": len(covered),
                "timing_sigma_hours": max(sigmas) * 24.0, "timing_err_known": eph["timing_err_known"],
                "depth_ppm_measured": depth_ppm, "depth_ppm_catalog": eph["depth_ppm"], "dip_snr": snr,
            })

    if not results:
        return {"label": None, "reason": "in_gap_or_poorly_timed" if n_predicted else "no_transit_in_sector"}

    detected = [r for r in results if np.isfinite(r["dip_snr"]) and r["dip_snr"] >= MIN_DIP_SNR]
    best = max(detected or results, key=lambda r: np.nan_to_num(r["dip_snr"], nan=-np.inf))
    classes = {r["cls"] for r in detected}
    if not detected:
        label, reason = None, "no_dip"
    elif len(classes) > 1:
        label, reason = None, "planet_and_false_positive_both_present"
    else:
        label, reason = classes.pop(), "ok"
    row = {k: v for k, v in best.items() if k != "cls"}
    row.update(label=label, reason=reason)
    return row


def process_one(task):
    tic, sector, ephemerides = task
    base = {"tic_id": tic, "sector": sector}
    try:
        lc = fetch_light_curve(tic, sector)
    except Exception as exc:
        return {**base, "label": None, "reason": f"error: {type(exc).__name__}: {exc}"}
    if lc is None:
        return None
    return {**base, **evaluate(*lc, ephemerides)}


def process_chunk(tasks):
    with ThreadPoolExecutor(max_workers=THREADS_PER_PROCESS) as pool:
        return [r for r in pool.map(process_one, tasks) if r is not None]


def run_sector(sector, eph_by_tic, executor):
    tasks = [(tic, sector, ephs) for tic, ephs in eph_by_tic.items()]
    chunks = [tasks[i:i + CHUNK] for i in range(0, len(tasks), CHUNK)]
    rows = []
    futures = [executor.submit(process_chunk, c) for c in chunks]
    for fut in as_completed(futures):
        rows += fut.result()
    return pd.DataFrame(rows)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("sectors", nargs="*", type=int, help="sectors to label (default: 56-81)")
    parser.add_argument("--max-tics", type=int, default=None, help="random subset of catalog stars, for testing")
    args = parser.parse_args()

    OUT_DIR.mkdir(exist_ok=True)
    eph, catalog_tics = load_catalogs()
    catalog_tics.to_parquet(OUT_DIR / "catalog_tics.parquet", index=False)
    eph.to_parquet(OUT_DIR / "ephemerides.parquet", index=False)

    eph_by_tic = {int(tic): g.drop(columns="tic_id").to_dict("records") for tic, g in eph.groupby("tic_id")}
    if args.max_tics:
        rng = np.random.default_rng(0)
        keep = rng.choice(list(eph_by_tic), size=min(args.max_tics, len(eph_by_tic)), replace=False)
        eph_by_tic = {int(t): eph_by_tic[int(t)] for t in keep}

    sectors = args.sectors or list(SECTORS)
    with ProcessPoolExecutor(max_workers=PROCESSES, mp_context=mp.get_context("spawn")) as executor:
        for sector in sectors:
            out_path = OUT_DIR / f"labels_s{sector:04d}.parquet"
            if out_path.exists() and not args.max_tics:
                previous = pd.read_parquet(out_path, columns=["reason"])
                if not previous.reason.str.startswith("error").any():
                    log(f"Sector {sector}: already labeled, skipping")
                    continue
            start = time.time()
            df = run_sector(sector, eph_by_tic, executor)
            if df.empty:
                log(f"Sector {sector}: no catalog stars observed")
                continue
            df.to_parquet(out_path, index=False)
            counts = df.label.fillna("unlabeled").value_counts().to_dict()
            n_errors = df.reason.str.startswith("error").sum()
            log(f"Sector {sector}: {len(df):,} catalog light curves, {counts}, "
                f"{n_errors} errors, {(time.time() - start) / 60:.1f} min")
            if n_errors:
                log(f"  Sector {sector} has fetch errors; rerun this sector to retry them")

    files = sorted(OUT_DIR.glob("labels_s*.parquet"))
    if files:
        all_labels = pd.concat([pd.read_parquet(p) for p in files], ignore_index=True)
        all_labels.to_parquet(OUT_DIR / "labels_all.parquet", index=False)
        log("Overall: " + str(all_labels.label.fillna("unlabeled").value_counts().to_dict()))
        log("Reasons: " + str(all_labels.reason.str.split(":").str[0].value_counts().to_dict()))


if __name__ == "__main__":
    main()
