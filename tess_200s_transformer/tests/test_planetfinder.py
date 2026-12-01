"""Unit tests. Run from tess_200s_transformer/ with: python -m pytest tests"""
from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import pyarrow as pa
import pyarrow.parquet as pq
import pytest
import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from planetfinder.augment import Augmenter, mirror, roll, split_and_swap  # noqa: E402
from planetfinder.data import (BalancedBatchSampler, LightCurveDataset, group_indices,  # noqa: E402
                               load_split)
from planetfinder.metrics import auc_by_negative_label, best_f1_threshold, binary_metrics  # noqa: E402
from planetfinder.model import PlanetTransformer, token_count  # noqa: E402

LENGTH = 1000


def aligned_input(length: int = LENGTH) -> np.ndarray:
    """Channels that are fixed functions of channel 0, so misalignment is detectable."""
    base = np.arange(length, dtype=np.float32)
    return np.stack([base, 2 * base, 3 * base])


@pytest.mark.parametrize("fn", [roll, split_and_swap])
def test_time_augmentations_keep_channels_aligned(fn):
    rng = np.random.default_rng(0)
    out = fn(aligned_input(), rng)
    assert out.shape == (3, LENGTH)
    np.testing.assert_array_equal(out[1], 2 * out[0])
    np.testing.assert_array_equal(out[2], 3 * out[0])
    np.testing.assert_array_equal(np.sort(out[0]), np.arange(LENGTH))


def test_mirror_reverses_time():
    out = mirror(aligned_input())
    np.testing.assert_array_equal(out[0], np.arange(LENGTH)[::-1])


def test_augmenter_preserves_shape():
    rng = np.random.default_rng(1)
    aug = Augmenter(prob=1.0)
    for _ in range(20):
        assert aug(aligned_input(), rng).shape == (3, LENGTH)


def test_model_output_shape_and_tokens():
    model = PlanetTransformer(d_model=32, n_layers=1, n_heads=2, ff_dim=64)
    x = torch.randn(4, 3, 11268)
    assert model(x).shape == (4,)
    assert token_count(11268) == 1409


def test_balanced_sampler_draws_equal_groups():
    labels = np.array(["planet"] * 10 + ["eclipsing_binary"] * 30 + ["false_positive"] * 5 + ["non_transit"] * 500)
    groups = group_indices(labels, {"planet": ["planet"], "eclipsing": ["eclipsing_binary", "false_positive"],
                                    "non_transit": ["non_transit"]})
    sampler = BalancedBatchSampler(groups, batch_size=30, iterations=5, seed=0)
    batches = list(sampler)
    assert len(batches) == 5
    for batch in batches:
        counts = {g: int(np.isin(batch, idx).sum()) for g, idx in groups.items()}
        assert counts == {"planet": 10, "eclipsing": 10, "non_transit": 10}
    sampler.set_epoch(0, start_iteration=3)
    assert list(sampler) == batches[3:]


def test_load_split_roundtrip(tmp_path):
    n, length = 7, 50
    rng = np.random.default_rng(0)
    series = {name: [rng.uniform(-1, 1, length).astype(np.float16) for _ in range(n)]
              for name in ("flux", "centroid", "background")}
    table = pa.table({
        "tic_id": pa.array(np.arange(n), pa.int64()),
        "sector": pa.array(np.full(n, 74), pa.int16()),
        "label": pa.array(["planet", "non_transit", "eclipsing_binary", "false_positive",
                           "non_transit", "planet", "non_transit"]),
        "n_real": pa.array(np.full(n, length), pa.int32()),
        **{name: pa.array([list(v) for v in vals], pa.list_(pa.float16())) for name, vals in series.items()},
    })
    (tmp_path / "data").mkdir()
    pq.write_table(table, tmp_path / "data" / "train-00000-of-00001.parquet")
    split = load_split(str(tmp_path), "train")
    assert split.x.shape == (n, 3, length) and split.x.dtype == np.float16
    np.testing.assert_array_equal(split.x[3, 1], series["centroid"][3])
    x, y = LightCurveDataset(split)[0]
    assert x.dtype == torch.float32 and float(y) == 1.0


def test_metrics():
    targets = np.array([0, 0, 1, 1])
    scores = np.array([0.1, 0.4, 0.35, 0.8])
    m = binary_metrics(targets, scores)
    assert m["auc_roc"] == pytest.approx(0.75)
    assert 0.0 < best_f1_threshold(targets, scores) <= 0.8


def test_preprocess_matches_training_build():
    """The search preprocessing must reproduce the training-set preprocessing exactly."""
    pytest.importorskip("boto3")
    pytest.importorskip("astropy")
    sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "data_pipeline"))
    import tess_200s_build_train as build
    from planetfinder.preprocess import preprocess

    rng = np.random.default_rng(3)
    for n, length in ((12000, 11585), (9000, 11585), (1500, 2000)):
        arrays = {
            "time": np.cumsum(np.full(n, 200 / 86400)) + 3000,
            "flux": 1000 + rng.normal(0, 2, n),
            "background": 50 + rng.normal(0, 1, n),
            "col": 1000 + rng.normal(0, 0.01, n),
            "row": 1500 + rng.normal(0, 0.01, n),
            "quality": np.where(rng.random(n) < 0.05, 4096, 0),
        }
        arrays["flux"][::997] += 400  # spikes
        arrays["flux"][rng.random(n) < 0.02] = np.nan
        expected, n_real_expected, t_expected = build.preprocess({k: v.copy() for k, v in arrays.items()}, length)
        x, n_real, t_kept = preprocess({k: v.copy() for k, v in arrays.items()}, length)
        for c, name in enumerate(("flux", "centroid", "background")):
            np.testing.assert_array_equal(x[c], expected[name])
        assert n_real == n_real_expected
        np.testing.assert_array_equal(t_kept, t_expected)


def test_auc_by_negative_label():
    labels = np.array(["planet", "planet", "eclipsing_binary", "eclipsing_binary", "non_transit", "non_transit"])
    scores = np.array([0.9, 0.6, 0.7, 0.5, 0.1, 0.2])
    out = auc_by_negative_label(labels, scores)
    assert out["planet_vs_non_transit"] == pytest.approx(1.0)
    assert out["planet_vs_eclipsing_binary"] == pytest.approx(0.75)
