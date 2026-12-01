"""Score every light curve in the raw Sectors 56-81 dataset to look for new planet candidates.

Rather than building a 290 GB preprocessed copy of all 4.16 million light curves, this streams the
raw dataset one file at a time (about 10,000 light curves each): download, preprocess with exactly
the training preprocessing (planetfinder/preprocess.py), score on the GPU, keep the scores, delete
the file. The next file downloads while the current one is processed.

Example:
    python search.py --checkpoint runs/run1/best.pt --output-dir search/run1
    python search.py --checkpoint runs/run1/best.pt --output-dir search/test --sectors 74 \
        --max-files 1 --max-rows 500 --remote          # quick test

Outputs in --output-dir (a rerun skips files already done, so it resumes after a disconnect):
    scores/sXXXX-part-NNN.parquet   tic_id, sector, tmag, n_real, score for every light curve
    top/sXXXX-part-NNN.parquet      the preprocessed arrays of the highest-scoring light curves
    skipped.csv                     light curves with too few good cadences to score
Then run candidates.py to turn the scores into a ranked candidate list.
"""
from __future__ import annotations

import argparse
import math
import multiprocessing as mp
import os
import re
import shutil
import sys
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import numpy as np
import pandas as pd
import pyarrow as pa
import pyarrow.parquet as pq
import torch

from planetfinder.inference import amp_dtype, autocast, get_device, load_model
from planetfinder.preprocess import SERIES, SOURCE_COLUMNS, DataQualityError, preprocess

SOURCE = "nyu-planet-finders/tess-ffi-200s-unbinned"
TRAIN_DATASET = "nyu-planet-finders/tess-ffi-200s-train"
SCALAR_COLUMNS = ["tic_id", "sector", "tmag"]
PART_PATTERN = re.compile(r"^s(\d{4})/part-(\d{3})\.parquet$")


def log(message: str) -> None:
    print(f"[{time.strftime('%Y-%m-%d %H:%M:%S')}] {message}", flush=True)


def training_length(train_dataset: str, cache_dir: str) -> int:
    """The fixed length the model was trained with, read from the training dataset's README."""
    from huggingface_hub import hf_hub_download
    readme = Path(hf_hub_download(train_dataset, "README.md", repo_type="dataset", cache_dir=cache_dir))
    match = re.search(r"float16 sequences of length (\d+)", readme.read_text())
    if not match:
        raise RuntimeError(f"Could not find the sequence length in the README of {train_dataset}; pass --length")
    return int(match.group(1))


def source_files(source: str, sectors: set[int] | None) -> list[str]:
    from huggingface_hub import HfApi
    files = [f for f in HfApi().list_repo_files(source, repo_type="dataset") if PART_PATTERN.match(f)]
    if sectors:
        files = [f for f in files if int(PART_PATTERN.match(f).group(1)) in sectors]
    return sorted(files)


def open_parquet(path: str) -> pq.ParquetFile:
    if path.startswith("hf://"):
        from huggingface_hub import HfFileSystem
        return pq.ParquetFile(HfFileSystem().open(path[len("hf://"):], "rb", block_size=2**22))
    return pq.ParquetFile(path)


def preprocess_row_group(task: tuple) -> dict:
    """Read one row group (up to 250 light curves) and preprocess every light curve in it."""
    path, row_group, length, max_rows = task
    table = open_parquet(path).read_row_group(row_group, columns=SCALAR_COLUMNS + list(SOURCE_COLUMNS))
    if max_rows is not None:
        table = table.slice(0, max_rows)
    n = table.num_rows
    lists = {}
    for source_name, name in SOURCE_COLUMNS.items():
        column = table.column(source_name).combine_chunks()
        lists[name] = (column.offsets.to_numpy(), column.values.to_numpy(zero_copy_only=False))

    keep, xs, n_real, skipped = [], [], [], []
    for i in range(n):
        arrays = {}
        for name, (offsets, values) in lists.items():
            segment = values[offsets[i]:offsets[i + 1]]
            arrays[name] = segment if name == "quality" else segment.astype(np.float64)
        try:
            x, real, _ = preprocess(arrays, length)
        except DataQualityError as exc:
            skipped.append((int(table.column("tic_id")[i].as_py()), int(table.column("sector")[i].as_py()), str(exc)))
            continue
        keep.append(i)
        xs.append(x)
        n_real.append(real)

    meta = table.select(SCALAR_COLUMNS).take(pa.array(keep, type=pa.int64())).to_pandas()
    meta["n_real"] = np.asarray(n_real, dtype=np.int32)
    x = np.stack(xs) if xs else np.empty((0, len(SERIES), length), dtype=np.float16)
    return {"meta": meta, "x": x, "skipped": skipped}


@torch.no_grad()
def score_array(model, x: np.ndarray, device, dtype, batch_size: int) -> np.ndarray:
    scores = []
    for start in range(0, len(x), batch_size):
        batch = torch.from_numpy(x[start:start + batch_size]).to(device, non_blocking=True).float()
        with autocast(device, dtype):
            logits = model(batch)
        scores.append(torch.sigmoid(logits.float()).cpu().numpy())
    return np.concatenate(scores) if scores else np.empty(0, dtype=np.float32)


def write_atomic(table: pa.Table, path: Path) -> None:
    tmp = path.with_suffix(".tmp")
    pq.write_table(table, tmp, compression="zstd")
    os.replace(tmp, path)


def top_table(meta: pd.DataFrame, x: np.ndarray, scores: np.ndarray, top_k: int) -> pa.Table:
    order = np.argsort(-scores)[:top_k]
    columns = {name: pa.array(meta[name].to_numpy()[order]) for name in meta.columns}
    columns["score"] = pa.array(scores[order], type=pa.float32())
    length = x.shape[-1]
    for c, name in enumerate(SERIES):
        values = pa.array(x[order, c].reshape(-1))
        offsets = pa.array(np.arange(len(order) + 1, dtype=np.int32) * length)
        columns[name] = pa.ListArray.from_arrays(offsets, values)
    return pa.table(columns)


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--checkpoint", required=True, help="trained model, e.g. runs/run1/best.pt")
    parser.add_argument("--output-dir", required=True)
    parser.add_argument("--source", default=SOURCE, help="raw light-curve dataset on Hugging Face")
    parser.add_argument("--train-dataset", default=TRAIN_DATASET, help="where to read the training length from")
    parser.add_argument("--length", type=int, default=None, help="override the training length")
    parser.add_argument("--sectors", type=int, nargs="*", default=None, help="only these sectors")
    parser.add_argument("--max-files", type=int, default=None, help="stop after this many files (testing)")
    parser.add_argument("--max-rows", type=int, default=None, help="light curves per file (testing)")
    parser.add_argument("--remote", action="store_true",
                        help="read row groups over HTTP instead of downloading whole files (testing)")
    parser.add_argument("--top-k", type=int, default=25, help="keep the arrays of this many top light curves per file")
    parser.add_argument("--batch-size", type=int, default=128)
    parser.add_argument("--workers", type=int, default=None, help="CPU processes for preprocessing")
    parser.add_argument("--cache-dir", default="hf_cache")
    args = parser.parse_args()

    out = Path(args.output_dir)
    (out / "scores").mkdir(parents=True, exist_ok=True)
    (out / "top").mkdir(exist_ok=True)
    download_dir = Path(args.cache_dir) / "search_download"
    download_dir.mkdir(parents=True, exist_ok=True)

    length = args.length or training_length(args.train_dataset, args.cache_dir)
    files = source_files(args.source, set(args.sectors) if args.sectors else None)
    if args.max_files:
        files = files[:args.max_files]
    todo = [f for f in files if not (out / "scores" / f.replace("/", "-")).exists()]
    log(f"Length {length}; {len(files)} source files, {len(files) - len(todo)} already scored, {len(todo)} to do")
    if not todo:
        return 0

    # Start the CPU workers before CUDA is initialized in this process.
    workers = args.workers or max(1, (os.cpu_count() or 2) - 1)
    pool = mp.get_context("fork" if sys.platform.startswith("linux") else "spawn").Pool(workers)
    device = get_device()
    dtype = amp_dtype(device)
    model, _, payload = load_model(Path(args.checkpoint), device)
    log(f"Model from epoch {payload.get('epoch')} on {device}; {workers} preprocessing workers")

    def fetch(name: str) -> str:
        if args.remote:
            return f"hf://datasets/{args.source}/{name}"
        from huggingface_hub import hf_hub_download
        return hf_hub_download(args.source, name, repo_type="dataset", local_dir=str(download_dir))

    start, done_rows = time.time(), 0
    with ThreadPoolExecutor(max_workers=1) as downloader:
        pending = downloader.submit(fetch, todo[0])
        for index, name in enumerate(todo):
            path = pending.result()
            if index + 1 < len(todo):
                pending = downloader.submit(fetch, todo[index + 1])

            n_groups = open_parquet(path).num_row_groups
            if args.max_rows:
                n_groups = min(n_groups, math.ceil(args.max_rows / 250))
            tasks = [(path, g, length, args.max_rows if args.max_rows and args.max_rows < 250 else None)
                     for g in range(n_groups)]

            metas, scores, xs, skipped = [], [], [], []
            for result in pool.imap(preprocess_row_group, tasks):
                metas.append(result["meta"])
                skipped.extend(result["skipped"])
                s = score_array(model, result["x"], device, dtype, args.batch_size)
                scores.append(s)
                keep = np.argsort(-s)[:args.top_k]
                xs.append((result["meta"].iloc[keep].reset_index(drop=True), result["x"][keep], s[keep]))

            meta = pd.concat(metas, ignore_index=True)
            all_scores = np.concatenate(scores)
            if args.max_rows:
                meta, all_scores = meta.iloc[:args.max_rows], all_scores[:args.max_rows]
            meta["score"] = all_scores.astype(np.float32)
            stem = name.replace("/", "-")
            write_atomic(pa.Table.from_pandas(meta, preserve_index=False), out / "scores" / stem)

            top_meta = pd.concat([m for m, _, _ in xs], ignore_index=True)
            top_x = np.concatenate([x for _, x, _ in xs])
            top_s = np.concatenate([s for _, _, s in xs])
            write_atomic(top_table(top_meta, top_x, top_s, args.top_k), out / "top" / stem)
            if skipped:
                pd.DataFrame(skipped, columns=["tic_id", "sector", "reason"]).to_csv(
                    out / "skipped.csv", mode="a", header=not (out / "skipped.csv").exists(), index=False)

            if not args.remote:
                Path(path).unlink(missing_ok=True)
            done_rows += len(meta)
            rate = done_rows / (time.time() - start)
            remaining = (len(todo) - index - 1) * len(meta) / max(rate, 1e-9)
            log(f"  {name}: {len(meta):,} scored, {len(skipped)} skipped, max score {all_scores.max():.3f}; "
                f"{index + 1}/{len(todo)} files, {rate:.0f} light curves/s, about {remaining / 3600:.1f} h left")

    pool.close()
    shutil.rmtree(download_dir, ignore_errors=True)
    log(f"Search finished. Run: python candidates.py --search-dir {out}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
