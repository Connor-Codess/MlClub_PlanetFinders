import io
import math
import multiprocessing as mp
import sys
import time
from concurrent.futures import ProcessPoolExecutor, ThreadPoolExecutor, as_completed
from pathlib import Path

import boto3
import numpy as np
import pyarrow as pa
import pyarrow.parquet as pq
from astropy.io import fits
from botocore import UNSIGNED
from botocore.config import Config

BUCKET = "stpubdata"
PREFIX = "mast/hlsp/tess-spoc/"
LC_SUFFIX = "_tess_v1_lc.fits"
OUT_DIR = Path("tessFFI_200s")
HF_REPO = "nyu-planet-finders/tess-ffi-200s-unbinned"
DONE_MARKER = OUT_DIR / "_REDUCE_DONE"

FIRST_SECTOR = 56
NEWEST_FIRST = True
TMAG_MAX = None
PROCESSES = 2
THREADS_PER_PROCESS = 8
CHUNK = 250
PART_STARS = 10000
MAX_PENDING_PARTS = 2

ARRAY_COLUMNS = [
    ("TIME", "time", "float64"),
    ("CADENCENO", "cadenceno", "int32"),
    ("SAP_FLUX", "sap_flux", "float32"),
    ("SAP_FLUX_ERR", "sap_flux_err", "float32"),
    ("PDCSAP_FLUX", "pdcsap_flux", "float32"),
    ("PDCSAP_FLUX_ERR", "pdcsap_flux_err", "float32"),
    ("SAP_BKG", "sap_bkg", "float32"),
    ("SAP_BKG_ERR", "sap_bkg_err", "float32"),
    ("MOM_CENTR1", "mom_centr1", "float32"),
    ("MOM_CENTR2", "mom_centr2", "float32"),
    ("POS_CORR1", "pos_corr1", "float32"),
    ("POS_CORR2", "pos_corr2", "float32"),
    ("QUALITY", "quality", "int32"),
]

SCALAR_COLUMNS = [
    ("tic_id", pa.int64()),
    ("sector", pa.int16()),
    ("camera", pa.int8()),
    ("ccd", pa.int8()),
    ("ra", pa.float64()),
    ("dec", pa.float64()),
    ("tmag", pa.float64()),
    ("teff", pa.float64()),
    ("logg", pa.float64()),
    ("radius", pa.float64()),
    ("mh", pa.float64()),
    ("cadence_s", pa.float32()),
    ("crowdsap", pa.float32()),
    ("flfrcsap", pa.float32()),
    ("cdpp0_5", pa.float32()),
    ("cdpp1_0", pa.float32()),
    ("cdpp2_0", pa.float32()),
    ("n_cadences", pa.int32()),
]

ARROW_TYPES = {"float64": pa.float64(), "float32": pa.float32(), "int32": pa.int32()}
SCHEMA = pa.schema(SCALAR_COLUMNS + [(name, pa.list_(ARROW_TYPES[dt])) for _, name, dt in ARRAY_COLUMNS])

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


def list_sectors():
    paginator = s3().get_paginator("list_objects_v2")
    sectors = []
    for page in paginator.paginate(Bucket=BUCKET, Prefix=PREFIX, Delimiter="/"):
        for p in page.get("CommonPrefixes", []):
            name = p["Prefix"].rstrip("/").split("/")[-1]
            if len(name) == 5 and name[0] == "s" and name[1:].isdigit() and int(name[1:]) >= FIRST_SECTOR:
                sectors.append(int(name[1:]))
    return sorted(sectors, reverse=NEWEST_FIRST)


def list_sector_keys(sector):
    paginator = s3().get_paginator("list_objects_v2")
    keys = []
    for page in paginator.paginate(Bucket=BUCKET, Prefix=f"{PREFIX}s{sector:04d}/"):
        keys += [o["Key"] for o in page.get("Contents", []) if o["Key"].endswith(LC_SUFFIX)]
    return sorted(keys)


def header_float(hdr, name):
    try:
        return float(hdr.get(name))
    except (TypeError, ValueError):
        return np.nan


def header_int(hdr, name, default=-1):
    try:
        return int(hdr.get(name))
    except (TypeError, ValueError):
        return default


def read_light_curve(key):
    body = s3().get_object(Bucket=BUCKET, Key=key)["Body"].read()
    with fits.open(io.BytesIO(body), memmap=False) as hdul:
        h0 = hdul[0].header
        tmag = header_float(h0, "TESSMAG")
        if TMAG_MAX is not None and not tmag <= TMAG_MAX:
            return None
        lc = hdul["LIGHTCURVE"]
        h1 = lc.header
        data = lc.data
        names = set(data.columns.names)
        time_arr = np.asarray(data["TIME"], dtype=np.float64)
        keep = np.isfinite(time_arr)
        if keep.sum() == 0:
            return None

        record = {
            "tic_id": header_int(h0, "TICID"),
            "sector": header_int(h0, "SECTOR"),
            "camera": header_int(h0, "CAMERA"),
            "ccd": header_int(h0, "CCD"),
            "ra": header_float(h0, "RA_OBJ"),
            "dec": header_float(h0, "DEC_OBJ"),
            "tmag": tmag,
            "teff": header_float(h0, "TEFF"),
            "logg": header_float(h0, "LOGG"),
            "radius": header_float(h0, "RADIUS"),
            "mh": header_float(h0, "MH"),
            "cadence_s": header_float(h1, "TIMEDEL") * 86400.0,
            "crowdsap": header_float(h1, "CROWDSAP"),
            "flfrcsap": header_float(h1, "FLFRCSAP"),
            "cdpp0_5": header_float(h1, "CDPP0_5"),
            "cdpp1_0": header_float(h1, "CDPP1_0"),
            "cdpp2_0": header_float(h1, "CDPP2_0"),
            "n_cadences": int(keep.sum()),
        }
        for source, name, dtype in ARRAY_COLUMNS:
            if source in names:
                record[name] = np.asarray(data[source])[keep].astype(dtype)
            else:
                fill = np.nan if dtype.startswith("float") else 0
                record[name] = np.full(int(keep.sum()), fill, dtype=dtype)
    return record


def _safe(key):
    try:
        return read_light_curve(key)
    except Exception:
        return None


def read_chunk(keys):
    with ThreadPoolExecutor(max_workers=THREADS_PER_PROCESS) as pool:
        results = list(pool.map(_safe, keys))
    rows = [r for r in results if r is not None]
    return pa.Table.from_pylist(rows, schema=SCHEMA), len(keys) - len(rows)


def hub_files():
    try:
        from huggingface_hub import HfApi
        return {f.path for f in HfApi().list_repo_tree(HF_REPO, repo_type="dataset", recursive=True)}
    except Exception as exc:
        log(f"Could not list {HF_REPO}: {exc}")
        return set()


def pending_parts():
    return list(OUT_DIR.glob("s*/part-*.parquet"))


def write_part(sector, part, keys, executor):
    out_path = OUT_DIR / f"s{sector:04d}" / f"part-{part:03d}.parquet"
    out_path.parent.mkdir(parents=True, exist_ok=True)
    tmp_path = out_path.with_suffix(".tmp")
    chunks = [keys[i:i + CHUNK] for i in range(0, len(keys), CHUNK)]
    written = failed = 0
    start = time.time()
    with pq.ParquetWriter(tmp_path, SCHEMA, compression="zstd") as writer:
        futures = set()
        chunk_iter = iter(chunks)
        for _ in range(PROCESSES * 2):
            nxt = next(chunk_iter, None)
            if nxt is not None:
                futures.add(executor.submit(read_chunk, nxt))
        while futures:
            finished = next(as_completed(futures))
            futures.remove(finished)
            table, n_failed = finished.result()
            if table.num_rows:
                writer.write_table(table)
            written += table.num_rows
            failed += n_failed
            nxt = next(chunk_iter, None)
            if nxt is not None:
                futures.add(executor.submit(read_chunk, nxt))
    tmp_path.rename(out_path)
    rate = len(keys) / max(time.time() - start, 1e-6)
    log(f"  s{sector:04d} part {part:03d}: {written:,} light curves, {failed} skipped, "
        f"{out_path.stat().st_size / 1e9:.2f} GB, {rate:.0f} files/s")


def main():
    OUT_DIR.mkdir(exist_ok=True)
    DONE_MARKER.unlink(missing_ok=True)
    for stale in OUT_DIR.rglob("*.tmp"):
        stale.unlink()

    only = {int(s) for s in sys.argv[1:]}
    on_hub = hub_files()
    sectors = [s for s in list_sectors() if not only or s in only]
    log(f"Tmag cut: {TMAG_MAX if TMAG_MAX is not None else 'none (all stars)'}")
    log(f"{len(sectors)} sectors to consider: {sectors[0] if sectors else '-'} ... {sectors[-1] if sectors else '-'}")

    with ProcessPoolExecutor(max_workers=PROCESSES, mp_context=mp.get_context("spawn")) as executor:
        for sector in sectors:
            sector_start = time.time()
            keys = list_sector_keys(sector)
            n_parts = math.ceil(len(keys) / PART_STARS)
            log(f"Sector {sector}: {len(keys):,} light curves in {n_parts} parts")
            for part in range(n_parts):
                name = f"s{sector:04d}/part-{part:03d}.parquet"
                if name in on_hub or (OUT_DIR / name).exists():
                    continue
                while len(pending_parts()) >= MAX_PENDING_PARTS:
                    time.sleep(20)
                try:
                    write_part(sector, part, keys[part * PART_STARS:(part + 1) * PART_STARS], executor)
                except Exception as exc:
                    log(f"  s{sector:04d} part {part:03d}: FAILED ({exc})")
            log(f"Sector {sector}: done in {(time.time() - sector_start) / 60:.1f} min")
    DONE_MARKER.touch()
    log("Reduction finished")


if __name__ == "__main__":
    main()