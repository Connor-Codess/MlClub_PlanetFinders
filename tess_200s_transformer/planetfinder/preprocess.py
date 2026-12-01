"""Turn one raw light curve into the model's input, exactly as the training set was built.

This mirrors `preprocess` in data_pipeline/tess_200s_build_train.py line for line, and
tests/test_planetfinder.py checks that both give identical output. Any light curve scored by the
model has to go through this function with the training length, or its score is meaningless.

Steps:
    1. Keep cadences with QUALITY == 0 where time, flux, background and both centroids are finite.
    2. Flux: cap values above median + 5 x 1.4826 x MAD (upward spikes only).
    3. Centroid: distance from the median position, sqrt((row - median)^2 + (col - median)^2).
    4. Truncate to `length`, or repeat from the start until `length` is reached.
    5. Standardize each series, map it linearly to [-1, 1], store as float16.
"""
from __future__ import annotations

import numpy as np

MIN_GOOD_CADENCES = 1_000
CLIP_SIGMA = 5.0
INPUTS = ("time", "flux", "background", "col", "row")
SERIES = ("flux", "centroid", "background")

# Column names in nyu-planet-finders/tess-ffi-200s-unbinned -> names used here.
SOURCE_COLUMNS = {"time": "time", "pdcsap_flux": "flux", "sap_bkg": "background",
                  "mom_centr1": "col", "mom_centr2": "row", "quality": "quality"}


class DataQualityError(ValueError):
    """A light curve with too few usable cadences to score."""


def good_mask(arrays: dict) -> np.ndarray:
    good = arrays["quality"] == 0
    for name in INPUTS:
        good &= np.isfinite(arrays[name])
    return good


def fix_length(x: np.ndarray, length: int) -> np.ndarray:
    return x[:length] if x.size >= length else np.resize(x, length)


def scale(x: np.ndarray) -> np.ndarray:
    std = x.std()
    if not np.isfinite(std) or std == 0:
        return np.zeros_like(x)
    z = (x - x.mean()) / std
    return 2.0 * (z - z.min()) / (z.max() - z.min()) - 1.0


def preprocess(arrays: dict, length: int):
    """arrays: float64 time, flux, background, col, row and integer quality.

    Returns ((3, length) float16 array of flux, centroid, background; number of real cadences;
    times of the kept cadences).
    """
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
    x = np.stack([scale(fix_length(s, length)).astype(np.float16) for s in (flux, centroid, background)])
    return x, n_real, arrays["time"][good][:n_real]
