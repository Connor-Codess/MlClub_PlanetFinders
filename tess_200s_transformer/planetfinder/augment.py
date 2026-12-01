"""Training-only augmentations from the paper: white noise, random roll, split-and-swap, mirroring.

All functions take x with shape (3, L) (flux, centroid, background) and move the three series
together in time, so a dip in flux stays aligned with any centroid shift that comes with it.
None of them change the label: a transit is still a transit when shifted, reordered or reversed.
"""
from __future__ import annotations

import numpy as np


def add_noise(x: np.ndarray, rng: np.random.Generator, std_max: float) -> np.ndarray:
    """Gaussian white noise with a random strength, independently per series and cadence."""
    std = rng.uniform(0.0, std_max)
    return x + rng.normal(0.0, std, size=x.shape).astype(x.dtype)


def roll(x: np.ndarray, rng: np.random.Generator) -> np.ndarray:
    """Circular shift in time by a random number of cadences."""
    return np.roll(x, int(rng.integers(x.shape[-1])), axis=-1)


def split_and_swap(x: np.ndarray, rng: np.random.Generator, max_segments: int = 4) -> np.ndarray:
    """Cut the light curve into 2..max_segments pieces at random points and reorder them.

    The paper names this augmentation without defining it; this is our interpretation. With two
    pieces it equals a roll; with more, it also breaks up the global ordering of the light curve.
    """
    length = x.shape[-1]
    k = int(rng.integers(2, max(2, max_segments) + 1))
    cuts = np.sort(rng.choice(np.arange(1, length), size=k - 1, replace=False))
    pieces = np.split(x, cuts, axis=-1)
    return np.concatenate([pieces[i] for i in rng.permutation(k)], axis=-1)


def mirror(x: np.ndarray) -> np.ndarray:
    """Reverse time. Transits and eclipses look the same backwards."""
    return x[..., ::-1].copy()


class Augmenter:
    """Applies each augmentation independently with probability `prob`."""

    def __init__(self, prob: float = 0.5, noise_std_max: float = 0.05, max_segments: int = 4):
        self.prob = prob
        self.noise_std_max = noise_std_max
        self.max_segments = max_segments

    def __call__(self, x: np.ndarray, rng: np.random.Generator) -> np.ndarray:
        if rng.random() < self.prob:
            x = roll(x, rng)
        if rng.random() < self.prob:
            x = split_and_swap(x, rng, self.max_segments)
        if rng.random() < self.prob:
            x = mirror(x)
        if rng.random() < self.prob:
            x = add_noise(x, rng, self.noise_std_max)
        return x
