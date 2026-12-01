"""Loading the training set and building class-balanced batches.

Each dataset row is one light curve: three float16 series (flux, centroid, background) of equal
length, already scaled to [-1, 1], plus its label. A split is loaded into memory once as a single
(N, 3, L) float16 array; at 60,000 light curves of ~11,000 points that is about 4 GB.
"""
from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

import numpy as np
import pyarrow.parquet as pq
import torch
from torch.utils.data import Dataset, Sampler

SERIES = ("flux", "centroid", "background")
META_COLUMNS = ("tic_id", "sector", "label", "source", "tmag", "n_real")


@dataclass
class Split:
    """One dataset split held in memory."""
    x: np.ndarray        # (N, 3, L) float16
    label: np.ndarray    # (N,) str
    tic_id: np.ndarray   # (N,) int64
    sector: np.ndarray   # (N,) int16
    n_real: np.ndarray   # (N,) int32, real cadences before repeat padding

    def __len__(self) -> int:
        return len(self.label)

    @property
    def length(self) -> int:
        return self.x.shape[-1]


def split_files(data: str, split: str, cache_dir: str = "hf_cache") -> list[Path]:
    """Parquet files of one split, from a local folder or downloaded from the Hugging Face Hub."""
    local = Path(data)
    if local.exists():
        files = sorted((local / "data").glob(f"{split}-*.parquet")) or sorted(local.glob(f"{split}-*.parquet"))
    else:
        from huggingface_hub import snapshot_download
        root = snapshot_download(repo_id=data, repo_type="dataset", cache_dir=cache_dir,
                                 allow_patterns=[f"data/{split}-*.parquet"])
        files = sorted(Path(root, "data").glob(f"{split}-*.parquet"))
    if not files:
        raise FileNotFoundError(f"No '{split}' parquet files found for {data}")
    return files


def load_split(data: str, split: str, cache_dir: str = "hf_cache", max_rows: int = 0) -> Split:
    """Read a split into one preallocated float16 array, file by file, to keep peak memory low."""
    files = split_files(data, split, cache_dir)
    counts = [pq.ParquetFile(f).metadata.num_rows for f in files]
    total = sum(counts) if not max_rows else min(max_rows, sum(counts))

    x = None
    meta = {name: [] for name in ("label", "tic_id", "sector", "n_real")}
    filled = 0
    for path, count in zip(files, counts):
        if filled >= total:
            break
        table = pq.read_table(path, columns=list(SERIES) + ["label", "tic_id", "sector", "n_real"])
        n = min(count, total - filled)
        table = table.slice(0, n)
        for c, name in enumerate(SERIES):
            values = table.column(name).combine_chunks().flatten().to_numpy(zero_copy_only=False)
            values = values.reshape(n, -1)
            if x is None:
                x = np.empty((total, len(SERIES), values.shape[1]), dtype=np.float16)
            x[filled:filled + n, c] = values
        for name in meta:
            meta[name].append(table.column(name).to_numpy(zero_copy_only=False))
        filled += n

    return Split(x=x,
                 label=np.concatenate(meta["label"]).astype(str),
                 tic_id=np.concatenate(meta["tic_id"]).astype(np.int64),
                 sector=np.concatenate(meta["sector"]).astype(np.int16),
                 n_real=np.concatenate(meta["n_real"]).astype(np.int32))


class LightCurveDataset(Dataset):
    """Returns (x, target): x is float32 (3, L), target is 1.0 for the positive label, else 0.0."""

    def __init__(self, split: Split, positive_label: str = "planet", augment=None):
        self.split = split
        self.targets = (split.label == positive_label).astype(np.float32)
        self.augment = augment
        self._rng = None

    def __len__(self) -> int:
        return len(self.split)

    def __getitem__(self, i: int):
        x = self.split.x[i].astype(np.float32)
        if self.augment is not None:
            if self._rng is None:
                # Seeded per worker process by PyTorch, so workers draw different augmentations.
                self._rng = np.random.default_rng(torch.initial_seed() % 2**32)
            x = self.augment(x, self._rng)
        return torch.from_numpy(np.ascontiguousarray(x)), torch.tensor(self.targets[i])


def group_indices(labels: np.ndarray, groups: dict[str, list[str]]) -> dict[str, np.ndarray]:
    """Row indices for each sampling group, e.g. {"planet": [...], "eclipsing": [...], ...}."""
    return {name: np.flatnonzero(np.isin(labels, members)) for name, members in groups.items()}


class BalancedBatchSampler(Sampler):
    """Yields batches with an equal number of rows from each group (as in the paper).

    Each group is drawn without replacement from its own shuffled queue, reshuffled when it runs
    out, so small groups (planets) repeat more often than large ones (non-transit). The order is a
    deterministic function of (seed, epoch), which lets training resume mid-epoch exactly.
    """

    def __init__(self, groups: dict[str, np.ndarray], batch_size: int, iterations: int, seed: int = 0):
        self.groups = {k: v for k, v in groups.items() if len(v)}
        if not self.groups:
            raise ValueError("All sampling groups are empty")
        self.batch_size = batch_size
        self.iterations = iterations
        self.seed = seed
        self.epoch = 0
        self.start_iteration = 0
        k = len(self.groups)
        self.per_group = [batch_size // k + (1 if i < batch_size % k else 0) for i in range(k)]

    def set_epoch(self, epoch: int, start_iteration: int = 0) -> None:
        self.epoch = epoch
        self.start_iteration = start_iteration

    def __len__(self) -> int:
        return self.iterations - self.start_iteration

    def __iter__(self):
        rng = np.random.default_rng([self.seed, self.epoch])
        queues = {name: rng.permutation(idx) for name, idx in self.groups.items()}
        pointers = {name: 0 for name in self.groups}

        def take(name: str, n: int) -> list[int]:
            out = []
            while len(out) < n:
                if pointers[name] >= len(queues[name]):
                    queues[name] = rng.permutation(self.groups[name])
                    pointers[name] = 0
                m = min(n - len(out), len(queues[name]) - pointers[name])
                out.extend(queues[name][pointers[name]:pointers[name] + m].tolist())
                pointers[name] += m
            return out

        for iteration in range(self.iterations):
            batch = []
            for name, n in zip(self.groups, self.per_group):
                batch.extend(take(name, n))
            rng.shuffle(batch)
            if iteration >= self.start_iteration:
                yield batch
