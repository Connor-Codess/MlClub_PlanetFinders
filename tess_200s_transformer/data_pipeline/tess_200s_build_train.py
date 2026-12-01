"""Build the 200 s TESS training dataset and publish it to Hugging Face.

Steps (each one is cached, so a rerun resumes where it stopped):
    1. Index the source dataset's per-star columns (tic_id, sector, tmag, ra, dec).
    2. Sample non-transit negatives: catalog stars excluded, one light curve per star, matched to
       the labeled set's sector and brightness mix, Gaia DR3 eclipsing binaries screened out.
    3. Pilot run on a sample to set the fixed length L (95th percentile of good-cadence counts).
    4. Fetch every light curve from MAST S3 and preprocess it: good cadences only, centroid shift
       from the median, upward-only 5-sigma flux clip, truncate/repeat to L, scale to [-1, 1], float16.
    5. Drop labeled light curves whose transit or eclipse was truncated away.
    6. Split 80/10/10 by star, stratified by label; write Hugging Face parquet files and a README.
    7. With --upload, publish to HF_DEST.

Requires tess_200s_labels.py in the same folder, and the outputs of tess_200s_labels.py and
tess_200s_eb_labels.py in labels_200s/.

Usage:
    python tess_200s_build_train.py --test --sectors 74    # small end-to-end test, nothing uploaded
    python tess_200s_build_train.py                        # full build, nothing uploaded
    python tess_200s_build_train.py --upload               # full build (resumes), then upload
"""
import argparse
import io
import json
import math
import multiprocessing as mp
import time
from concurrent.futures import ProcessPoolExecutor, ThreadPoolExecutor, as_completed
from pathlib import Path

import numpy as np
import pandas as pd
import pyarrow as pa
import pyarrow.parquet as pq
from astropy.io import fits

from tess_200s_labels import BUCKET, CADENCE_DAYS, MAX_SIGMA_FRAC, MIN_COVERAGE, lc_key, log, s3

HF_SOURCE = "datasets/nyu-planet-finders/tess-ffi-200s-unbinned"
HF_DEST = "nyu-planet-finders/tess-ffi-200s-train"
LABEL_DIR = Path("labels_200s")
CACHE_DIR = Path("train_200s_cache")

N_NEGATIVES = 50_000
PILOT_SIZE = 2_000
LENGTH_PERCENTILE = 95
MIN_GOOD_CADENCES = 1_000
CLIP_SIGMA = 5.0
TMAG_BIN = 0.5
SPLIT_FRACTIONS = {"train": 0.8, "validation": 0.1, "test": 0.1}
SEED = 0
GAIA_MATCH_ARCSEC = 2.0
ROWS_PER_FILE = 5_000

PROCESSES = 2
THREADS_PER_PROCESS = 16
CHUNK = 250

INDEX_COLUMNS = ["tic_id", "sector", "tmag", "ra", "dec"]
FITS_COLUMNS = [("time", "TIME"), ("flux", "PDCSAP_FLUX"), ("background", "SAP_BKG"),
                ("col", "MOM_CENTR1"), ("row", "MOM_CENTR2")]
SERIES = ["flux", "centroid", "background"]
SHARD_SCHEMA = pa.schema(
    [("tic_id", pa.int64()), ("sector", pa.int16()), ("label", pa.string()), ("source", pa.string()),
     ("tmag", pa.float32()), ("n_real", pa.int32()), ("t_start", pa.float64()), ("t_end", pa.float64())]
    + [(name, pa.list_(pa.float16())) for name in SERIES]
)


class DataQualityError(ValueError):
    """A light curve that cannot be used; not worth retrying."""


# ----------------------------------------------------------------------------------------------
# Light-curve processing (runs in worker processes)
# ----------------------------------------------------------------------------------------------

def fetch_arrays(tic, sector):
    body = s3().get_object(Bucket=BUCKET, Key=lc_key(tic, sector))["Body"].read()
    with fits.open(io.BytesIO(body), memmap=False) as hdul:
        data = hdul["LIGHTCURVE"].data
        arrays = {name: np.asarray(data[col], dtype=np.float64) for name, col in FITS_COLUMNS}
        arrays["quality"] = np.asarray(data["QUALITY"])
    return arrays


def good_mask(arrays):
    good = arrays["quality"] == 0
    for name, _ in FITS_COLUMNS:
        good &= np.isfinite(arrays[name])
    return good


def fix_length(x, length):
    """Truncate, or repeat from the start until the series reaches `length` (as in the paper)."""
    return x[:length] if x.size >= length else np.resize(x, length)


def scale(x):
    """Standardize, then map linearly to [-1, 1] (as in the paper)."""
    std = x.std()
    if not np.isfinite(std) or std == 0:
        return np.zeros_like(x)
    z = (x - x.mean()) / std
    return 2.0 * (z - z.min()) / (z.max() - z.min()) - 1.0


def preprocess(arrays, length):
    """Return the three channels as float16 arrays of `length`, the number of real points, and
    the kept cadence times."""
    good = good_mask(arrays)
    n_good = int(good.sum())
    if n_good < MIN_GOOD_CADENCES:
        raise DataQualityError(f"only {n_good} good cadences")

    flux = arrays["flux"][good]
    median = np.median(flux)
    sigma = 1.4826 * np.median(np.abs(flux - median))
    if sigma > 0:
        flux = np.minimum(flux, median + CLIP_SIGMA * sigma)

    row, col = arrays["row"][good], arrays["col"][good]
    centroid = np.hypot(row - np.median(row), col - np.median(col))
    background = arrays["background"][good]

    n_real = min(n_good, length)
    channels = {name: scale(fix_length(x, length)).astype(np.float16)
                for name, x in zip(SERIES, (flux, centroid, background))}
    return channels, n_real, arrays["time"][good][:n_real]


def signal_visible(t_kept, ephemerides):
    """True if any catalog transit or eclipse lands on the kept cadences and is well timed."""
    for eph in ephemerides:
        period, epoch, duration = eph["period"], eph["epoch_btjd"], eph["duration_days"]
        n_expected = max(int(duration / CADENCE_DAYS), 1)
        n_first = int(np.ceil((t_kept[0] - epoch) / period))
        n_last = int(np.floor((t_kept[-1] - epoch) / period))
        for n in range(n_first, n_last + 1):
            mid = epoch + n * period
            if np.hypot(eph["epoch_err"], n * eph["period_err"]) >= MAX_SIGMA_FRAC * duration:
                continue
            if np.count_nonzero(np.abs(t_kept - mid) < duration / 2) >= MIN_COVERAGE * n_expected:
                return True
    return False


def process_row(task, length):
    """Return ("ok", record), ("hidden", None), ("bad", message) or ("retry", message)."""
    try:
        arrays = fetch_arrays(task["tic_id"], task["sector"])
        channels, n_real, t_kept = preprocess(arrays, length)
    except DataQualityError as exc:
        return "bad", str(exc)
    except Exception as exc:
        return "retry", f"{type(exc).__name__}: {exc}"

    if task["ephemerides"] and not signal_visible(t_kept, task["ephemerides"]):
        return "hidden", None
    record = {k: task[k] for k in ("tic_id", "sector", "label", "source", "tmag")}
    record.update(n_real=n_real, t_start=float(t_kept[0]), t_end=float(t_kept[-1]), **channels)
    return "ok", record


def list_column(arrays):
    values = pa.array(np.concatenate(arrays)) if arrays else pa.array([], type=pa.float16())
    offsets = pa.array(np.concatenate([[0], np.cumsum([a.size for a in arrays])]).astype(np.int32))
    return pa.ListArray.from_arrays(offsets, values)


def process_chunk(chunk_id, tasks, length, shard_dir):
    """Process one chunk and write its shard. A chunk with retryable errors writes no shard,
    so the next run retries it."""
    with ThreadPoolExecutor(max_workers=THREADS_PER_PROCESS) as pool:
        results = list(pool.map(lambda t: process_row(t, length), tasks))

    status = {"ok": 0, "hidden": 0, "bad": 0, "retry": 0}
    problems, records = [], []
    for task, (kind, payload) in zip(tasks, results):
        status[kind] += 1
        if kind == "ok":
            records.append(payload)
        elif kind in ("bad", "retry"):
            problems.append({"tic_id": task["tic_id"], "sector": task["sector"], "kind": kind, "message": payload})
        elif kind == "hidden":
            problems.append({"tic_id": task["tic_id"], "sector": task["sector"], "kind": kind,
                             "message": "labeled signal not in kept window"})

    if status["retry"] == 0:
        columns = {name: pa.array([r[name] for r in records], type=SHARD_SCHEMA.field(name).type)
                   for name in SHARD_SCHEMA.names if name not in SERIES}
        columns.update({name: list_column([r[name] for r in records]) for name in SERIES})
        table = pa.table(columns, schema=SHARD_SCHEMA)
        out = shard_dir / f"chunk-{chunk_id:05d}.parquet"
        tmp = out.with_suffix(".tmp")
        pq.write_table(table, tmp, compression="zstd")
        tmp.rename(out)
        pd.DataFrame(problems, columns=["tic_id", "sector", "kind", "message"]).to_csv(
            shard_dir / f"chunk-{chunk_id:05d}.problems.csv", index=False)
    return chunk_id, status, problems


# ----------------------------------------------------------------------------------------------
# Stages (run in the main process)
# ----------------------------------------------------------------------------------------------

def build_index(sectors):
    """Per-star columns of every light curve in the source dataset."""
    name = "index_all.parquet" if not sectors else f"index_s{'-'.join(map(str, sorted(sectors)))}.parquet"
    path = CACHE_DIR / name
    if path.exists():
        return pd.read_parquet(path)

    import pyarrow.fs as pafs
    from huggingface_hub import HfFileSystem
    fs = HfFileSystem()
    files = sorted(fs.glob(f"{HF_SOURCE}/s*/part-*.parquet"))
    if sectors:
        files = [f for f in files if int(f.split("/s")[-1][:4]) in sectors]
    log(f"Indexing {len(files)} source files (per-star columns only)")

    # Arrow's reader with pre_buffer fetches each file's scattered column chunks concurrently.
    pa.set_io_thread_count(64)
    arrow_fs = pafs.PyFileSystem(pafs.FSSpecHandler(fs))

    def read(path_in_repo):
        return pq.read_table(path_in_repo, filesystem=arrow_fs, columns=INDEX_COLUMNS,
                             pre_buffer=True).to_pandas()

    frames = []
    with ThreadPoolExecutor(max_workers=32) as pool:
        for i, frame in enumerate(pool.map(read, files), 1):
            frames.append(frame)
            if i % 50 == 0 or i == len(files):
                log(f"  indexed {i}/{len(files)} files")
    index = pd.concat(frames, ignore_index=True)
    index.to_parquet(path, index=False)
    log(f"Index: {len(index):,} light curves on {index.tic_id.nunique():,} stars")
    return index


def load_gaia_ebs():
    """Gaia DR3 eclipsing binaries, positions propagated to epoch 2000 to match TIC coordinates.
    Returns None if the Gaia archive cannot be reached."""
    path = CACHE_DIR / "gaia_dr3_ebs.parquet"
    if path.exists():
        return pd.read_parquet(path)
    try:
        from astroquery.gaia import Gaia
        Gaia.ROW_LIMIT = -1
        log("Downloading Gaia DR3 eclipsing-binary positions (about 2.2 million rows)")
        job = Gaia.launch_job_async(
            "SELECT g.ra, g.dec, g.pmra, g.pmdec FROM gaiadr3.vari_eclipsing_binary AS e "
            "JOIN gaiadr3.gaia_source AS g ON e.source_id = g.source_id")
        table = job.get_results().to_pandas()
    except Exception as exc:
        log(f"Gaia screening skipped, archive not reachable: {type(exc).__name__}: {exc}")
        return None

    years = 16.0
    pmra = table["pmra"].fillna(0.0).to_numpy()
    pmdec = table["pmdec"].fillna(0.0).to_numpy()
    dec = table["dec"].to_numpy()
    gaia = pd.DataFrame({
        "ra": table["ra"].to_numpy() - pmra * years / 3.6e6 / np.cos(np.radians(dec)),
        "dec": dec - pmdec * years / 3.6e6,
    })
    gaia.to_parquet(path, index=False)
    log(f"Gaia DR3 eclipsing binaries: {len(gaia):,}")
    return gaia


def gaia_matched_tics(pool, gaia):
    from astropy import units as u
    from astropy.coordinates import SkyCoord
    stars = pool.drop_duplicates("tic_id")[["tic_id", "ra", "dec"]].dropna()
    ours = SkyCoord(stars.ra.to_numpy() * u.deg, stars.dec.to_numpy() * u.deg)
    theirs = SkyCoord(gaia.ra.to_numpy() * u.deg, gaia.dec.to_numpy() * u.deg)
    _, sep, _ = ours.match_to_catalog_sky(theirs)
    return set(stars.tic_id[sep.arcsec < GAIA_MATCH_ARCSEC])


def cell_key(df):
    """Sector and brightness bin, as one integer."""
    tmag_bin = np.floor(df.tmag.to_numpy() / TMAG_BIN)
    tmag_bin = np.where(np.isfinite(tmag_bin), tmag_bin, -1).astype(np.int64)
    return df.sector.to_numpy().astype(np.int64) * 1000 + tmag_bin


def sample_negatives(index, labeled, excluded, n, rng, use_gaia):
    pool = index[~index.tic_id.isin(excluded)].copy()
    log(f"Negative pool: {len(pool):,} light curves on {pool.tic_id.nunique():,} stars after catalog exclusion")

    if use_gaia:
        gaia = load_gaia_ebs()
        if gaia is not None:
            flagged = gaia_matched_tics(pool, gaia)
            pool = pool[~pool.tic_id.isin(flagged)]
            log(f"Removed {len(flagged):,} stars matching Gaia DR3 eclipsing binaries")

    pool["cell"] = cell_key(pool)
    pool = pool.sample(frac=1.0, random_state=int(rng.integers(2**31)))
    target = pd.Series(cell_key(labeled)).value_counts(normalize=True)
    quota = (target * n).round().astype(int)
    by_cell = {c: g for c, g in pool.groupby("cell")}

    used, picks = set(), []
    for cell, k in quota.sort_index().items():
        candidates = by_cell.get(cell)
        if candidates is None or k <= 0:
            continue
        take = candidates[~candidates.tic_id.isin(used)].head(k)
        picks.append(take)
        used.update(take.tic_id)

    negatives = pd.concat(picks, ignore_index=True) if picks else pool.head(0)
    shortfall = n - len(negatives)
    if shortfall > 0:
        rest = pool[~pool.tic_id.isin(used)].drop_duplicates("tic_id").head(shortfall)
        negatives = pd.concat([negatives, rest], ignore_index=True)
        log(f"{shortfall:,} negatives drawn outside the matched cells (thin sector/brightness bins)")
    negatives = negatives.assign(label="non_transit", source="random")
    return negatives[["tic_id", "sector", "tmag", "label", "source"]]


def attach_ephemerides(labeled):
    """Ephemerides of the exact catalog signal behind each label (both eclipses for EBs)."""
    cols = ["source", "period", "period_err", "epoch_btjd", "epoch_err", "duration_days"]
    eph = pd.concat([pd.read_parquet(LABEL_DIR / "ephemerides.parquet", columns=cols),
                     pd.read_parquet(LABEL_DIR / "eb_ephemerides.parquet", columns=cols)], ignore_index=True)

    def base(source):
        for suffix in (" primary", " secondary"):
            if source.endswith(suffix):
                return source[: -len(suffix)]
        return source

    eph["base"] = eph.source.map(base)
    by_base = {b: g.drop(columns=["source", "base"]).to_dict("records") for b, g in eph.groupby("base")}
    return labeled.source.map(lambda s: by_base.get(base(s), []))


def choose_length(tasks, work_dir, pilot_size, rng):
    config_path = work_dir / "config.json"
    if config_path.exists():
        return json.loads(config_path.read_text())["length"]

    sample = tasks.sample(n=min(pilot_size, len(tasks)), random_state=int(rng.integers(2**31)))
    log(f"Pilot: counting good cadences on {len(sample):,} light curves")

    def count(row):
        try:
            return int(good_mask(fetch_arrays(row.tic_id, row.sector)).sum())
        except Exception:
            return None

    with ThreadPoolExecutor(max_workers=32) as pool:
        counts = np.array([c for c in pool.map(count, sample.itertuples()) if c is not None])
    length = int(np.percentile(counts, LENGTH_PERCENTILE))
    pct = {p: int(np.percentile(counts, p)) for p in (5, 25, 50, 75, 95, 99)}
    log(f"Good cadences per light curve, percentiles: {pct}; max {counts.max()}")
    log(f"L = {length} ({LENGTH_PERCENTILE}th percentile); "
        f"{(counts > length).mean():.1%} of light curves will be truncated")
    config_path.write_text(json.dumps({"length": length, "pilot_percentiles": pct}, indent=2))
    return length


def run_chunks(tasks, length, shard_dir):
    shard_dir.mkdir(parents=True, exist_ok=True)
    for stale in shard_dir.glob("*.tmp"):
        stale.unlink()
    records = tasks.to_dict("records")
    chunks = [(i, records[i * CHUNK:(i + 1) * CHUNK]) for i in range(math.ceil(len(records) / CHUNK))]
    todo = [(i, c) for i, c in chunks if not (shard_dir / f"chunk-{i:05d}.parquet").exists()]
    log(f"{len(chunks)} chunks of {CHUNK}; {len(chunks) - len(todo)} already done, {len(todo)} to process")

    totals = {"ok": 0, "hidden": 0, "bad": 0, "retry": 0}
    failed_chunks = 0
    start = time.time()
    with ProcessPoolExecutor(max_workers=PROCESSES, mp_context=mp.get_context("spawn")) as executor:
        futures = [executor.submit(process_chunk, i, c, length, shard_dir) for i, c in todo]
        for done, fut in enumerate(as_completed(futures), 1):
            chunk_id, status, _ = fut.result()
            for k, v in status.items():
                totals[k] += v
            if status["retry"]:
                failed_chunks += 1
            if done % 20 == 0 or done == len(futures):
                rate = sum(totals.values()) / max(time.time() - start, 1e-6)
                log(f"  {done}/{len(futures)} chunks, {totals}, {rate:.0f} light curves/s")
    return failed_chunks


def assign_splits(meta, rng):
    star_label = meta.groupby("tic_id").label.agg(lambda s: s.value_counts().index[0])
    split = {}
    for _, tics in star_label.groupby(star_label):
        order = tics.index.to_numpy().copy()
        rng.shuffle(order)
        n_train = int(round(len(order) * SPLIT_FRACTIONS["train"]))
        n_val = int(round(len(order) * SPLIT_FRACTIONS["validation"]))
        for i, tic in enumerate(order):
            split[tic] = "train" if i < n_train else "validation" if i < n_train + n_val else "test"
    return meta.tic_id.map(split)


def assemble(shard_dir, hub_dir, length, rng):
    shards = sorted(shard_dir.glob("chunk-*.parquet"))
    meta = pd.concat([pq.read_table(p, columns=["tic_id", "sector", "label"]).to_pandas().assign(shard=p.name)
                      for p in shards], ignore_index=True)
    meta["split"] = assign_splits(meta, rng)

    data_dir = hub_dir / "data"
    data_dir.mkdir(parents=True, exist_ok=True)
    for old in data_dir.glob("*.parquet"):
        old.unlink()

    n_files = {s: max(1, math.ceil((meta.split == s).sum() / ROWS_PER_FILE)) for s in SPLIT_FRACTIONS}
    writers = {s: {"index": 0, "rows": 0, "writer": None} for s in SPLIT_FRACTIONS}
    schema = SHARD_SCHEMA

    def writer_for(split):
        w = writers[split]
        if w["writer"] is None or w["rows"] >= ROWS_PER_FILE:
            if w["writer"] is not None:
                w["writer"].close()
                w["index"] += 1
            path = data_dir / f"{split}-{w['index']:05d}-of-{n_files[split]:05d}.parquet"
            w["writer"] = pq.ParquetWriter(path, schema, compression="zstd")
            w["rows"] = 0
        return w

    shard_split = {name: g for name, g in meta.groupby("shard")}
    for p in shards:
        table = pq.read_table(p)
        splits = shard_split[p.name].split.to_numpy()
        for split in SPLIT_FRACTIONS:
            part = table.filter(pa.array(splits == split))
            offset = 0
            while offset < part.num_rows:
                w = writer_for(split)
                n = min(ROWS_PER_FILE - w["rows"], part.num_rows - offset)
                w["writer"].write_table(part.slice(offset, n))
                w["rows"] += n
                offset += n
    for w in writers.values():
        if w["writer"] is not None:
            w["writer"].close()

    counts = meta.groupby(["split", "label"]).size().unstack(fill_value=0)
    stars = meta.groupby(["split", "label"]).tic_id.nunique().unstack(fill_value=0)
    (hub_dir / "README.md").write_text(readme(length, counts, stars))
    log("Rows per split and label:\n" + counts.to_string())
    log("Stars per split and label:\n" + stars.to_string())


def readme(length, counts, stars):
    return f"""---
license: cc-by-4.0
pretty_name: TESS FFI 200 s training set (planets, eclipsing binaries, false positives, non-transit)
tags:
- astronomy
- exoplanets
- tess
- light-curves
- time-series
configs:
- config_name: default
  data_files:
  - split: train
    path: data/train-*.parquet
  - split: validation
    path: data/validation-*.parquet
  - split: test
    path: data/test-*.parquet
---

# TESS FFI 200 s training set

Labeled TESS-SPOC full-frame-image light curves from Sectors 56-81 (200 s cadence, unbinned),
preprocessed for transit classification following Salinas et al. (arXiv:2502.07542), adapted to
200 s data. Source light curves: `nyu-planet-finders/tess-ffi-200s-unbinned` (TESS-SPOC HLSP,
Caldwell et al. 2020).

## Rows

Rows per split and label:

```
{counts.to_string()}
```

Unique stars per split and label:

```
{stars.to_string()}
```

## Columns

- `tic_id`, `sector`: identify the source light curve.
- `label`: `planet`, `false_positive`, `eclipsing_binary` or `non_transit`.
- `source`: catalog entry behind the label (`random` for non-transit).
- `tmag`: TESS magnitude.
- `n_real`: number of real cadences before repeat padding (at most {length}).
- `t_start`, `t_end`: time range of the kept cadences (BTJD).
- `flux`, `centroid`, `background`: float16 sequences of length {length}, each scaled to [-1, 1].

## Labels

- `planet`: ExoFOP TOIs with TFOPWG disposition CP or KP, and NASA Exoplanet Archive confirmed
  transiting planets (PSCompPars).
- `false_positive`: ExoFOP TOIs with TFOPWG disposition FP.
- `eclipsing_binary`: TESS-EBs catalog (Prsa et al. 2022).
- `non_transit`: random light curves of stars in none of the above catalogs, one per star,
  matched to the labeled set's sector and TESS-magnitude ({TMAG_BIN} mag bins) distribution,
  with Gaia DR3 eclipsing binaries removed when the Gaia archive was reachable.

A light curve is labeled only if the catalog ephemeris, projected into its sector, puts a
well-timed transit or eclipse on good cadences (timing uncertainty under {MAX_SIGMA_FRAC:.0%} of the
duration, at least {MIN_COVERAGE:.0%} of in-transit cadences good), the measured dip has SNR >= 5,
and the measured depth is within 0.5-2x of the catalog depth (0.33-3x for eclipsing binaries).
Light curves labeled both planet and eclipsing binary are excluded. Labeled light curves whose
signal falls only in the truncated part are excluded.

## Preprocessing

1. Keep cadences with QUALITY == 0 and finite TIME, PDCSAP_FLUX, SAP_BKG, MOM_CENTR1, MOM_CENTR2
   (gaps are removed, not interpolated).
2. Flux: values above median + {CLIP_SIGMA:g} x 1.4826 x MAD are capped (upward only; dips are untouched).
3. Centroid: sqrt((MOM_CENTR2 - median)^2 + (MOM_CENTR1 - median)^2), the shift from the median position.
4. Background: SAP_BKG.
5. Length fixed to {length} cadences ({LENGTH_PERCENTILE}th percentile of good-cadence counts in a pilot
   sample): longer light curves are truncated, shorter ones are repeated from the start.
6. Each series is standardized, then scaled linearly to [-1, 1], and stored as float16.

## Splits

80/10/10 train/validation/test, grouped by `tic_id` so no star appears in more than one split,
stratified by label, seed {SEED}.
"""


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--sectors", nargs="*", type=int, default=None, help="restrict to these sectors")
    parser.add_argument("--test", action="store_true", help="small run in train_200s_test/, never uploaded")
    parser.add_argument("--no-gaia", action="store_true", help="skip Gaia DR3 eclipsing-binary screening")
    parser.add_argument("--upload", action="store_true", help=f"upload the result to {HF_DEST}")
    args = parser.parse_args()

    if tuple(int(x) for x in pa.__version__.split(".")[:2]) < (15, 0):
        raise SystemExit(f"pyarrow >= 15 is needed for float16 parquet, found {pa.__version__}")
    if args.test and args.upload:
        raise SystemExit("--test runs are never uploaded")

    work_dir = Path("train_200s_test" if args.test else "train_200s")
    work_dir.mkdir(exist_ok=True)
    CACHE_DIR.mkdir(exist_ok=True)
    rng = np.random.default_rng(SEED)
    sectors = set(args.sectors) if args.sectors else None

    tasks_path = work_dir / "tasks.parquet"
    if tasks_path.exists():
        tasks = pd.read_parquet(tasks_path)
        tasks["ephemerides"] = tasks.ephemerides_json.map(json.loads)
        log(f"Loaded {len(tasks):,} tasks from {tasks_path}")
    else:
        index = build_index(sectors)
        labeled = pd.read_parquet(LABEL_DIR / "labels_clean_all_classes.parquet")
        if sectors:
            labeled = labeled[labeled.sector.isin(sectors)]
        labeled = labeled.merge(index[["tic_id", "sector", "tmag"]].drop_duplicates(["tic_id", "sector"]),
                                on=["tic_id", "sector"], how="inner")
        if args.test:
            labeled = labeled.sample(n=min(300, len(labeled)), random_state=SEED)
        labeled["ephemerides"] = attach_ephemerides(labeled)
        missing = (labeled.ephemerides.map(len) == 0).sum()
        if missing:
            log(f"Warning: {missing} labeled rows have no matching ephemeris and will not be truncation-checked")
        log("Labeled light curves: " + str(labeled.label.value_counts().to_dict()))

        excluded = set(pd.read_parquet(LABEL_DIR / "catalog_tics.parquet").tic_id)
        n_neg = 500 if args.test else N_NEGATIVES
        negatives = sample_negatives(index, labeled, excluded, n_neg, rng, use_gaia=not args.no_gaia)
        negatives["ephemerides"] = [[] for _ in range(len(negatives))]
        log(f"Negatives: {len(negatives):,} light curves on {negatives.tic_id.nunique():,} stars")

        tasks = pd.concat([labeled[negatives.columns], negatives], ignore_index=True)
        tasks = tasks.sample(frac=1.0, random_state=SEED).reset_index(drop=True)
        tasks["tic_id"] = tasks.tic_id.astype("int64")
        tasks["sector"] = tasks.sector.astype("int64")
        tasks.assign(ephemerides_json=tasks.ephemerides.map(json.dumps)).drop(columns="ephemerides") \
            .to_parquet(tasks_path, index=False)

    length = choose_length(tasks, work_dir, 200 if args.test else PILOT_SIZE, rng)

    shard_dir = work_dir / "shards"
    failed = run_chunks(tasks.drop(columns=[c for c in tasks.columns if c == "ephemerides_json"]),
                        length, shard_dir)
    problems = pd.concat([pd.read_csv(p) for p in sorted(shard_dir.glob("chunk-*.problems.csv"))
                          if p.stat().st_size > 0], ignore_index=True) \
        if any(shard_dir.glob("chunk-*.problems.csv")) else pd.DataFrame(columns=["kind"])
    problems.to_csv(work_dir / "problems.csv", index=False)
    log("Excluded light curves: " + str(problems.kind.value_counts().to_dict()) + " (details in problems.csv)")
    if failed:
        log(f"{failed} chunks had fetch errors and were not saved; rerun the same command to retry them")
        return

    hub_dir = work_dir / "hub"
    assemble(shard_dir, hub_dir, length, np.random.default_rng(SEED))
    size_gb = sum(p.stat().st_size for p in (hub_dir / "data").glob("*.parquet")) / 1e9
    log(f"Dataset written to {hub_dir}/ ({size_gb:.2f} GB)")

    if args.upload:
        from huggingface_hub import HfApi
        api = HfApi()
        api.create_repo(HF_DEST, repo_type="dataset", exist_ok=True)
        log(f"Uploading to {HF_DEST}")
        api.upload_folder(folder_path=str(hub_dir), repo_id=HF_DEST, repo_type="dataset",
                          commit_message="Add 200 s training set")
        log(f"Uploaded: https://huggingface.co/datasets/{HF_DEST}")
    else:
        log("Not uploaded. Inspect the files, then rerun with --upload (completed steps are reused)")


if __name__ == "__main__":
    main()
