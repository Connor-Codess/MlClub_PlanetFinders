"""DAVE's SWEET test: sinusoidal out-of-transit variability at half, one and twice the period.

A BLS search can lock onto stellar variability (spots, ellipsoidal binaries). SWEET fits a sine
wave to the out-of-transit flux phased at P/2, P and 2P and reports its amplitude in sigma.
dispositionTask marks the signal "not transit-like" if any of the three exceeds 3.5 sigma. The
least-squares sine fit follows SweetFitOotFlux: sine and cosine terms at the phasing period.
"""
from __future__ import annotations

import numpy as np

from planetfinder.dave.centroids import mark_transit_cadences

FAIL_SIGMA = 3.5   # dispositionTask: sweet_th


def _sine_amplitude(phase: np.ndarray, flux: np.ndarray, period: float):
    design = np.c_[np.sin(2 * np.pi * phase / period), np.cos(2 * np.pi * phase / period)]
    coeffs, residuals, rank, _ = np.linalg.lstsq(design, flux, rcond=None)
    dof = max(len(flux) - 2, 1)
    resid = flux - design @ coeffs
    cov = np.linalg.pinv(design.T @ design) * (resid @ resid) / dof
    amp = float(np.hypot(*coeffs))
    if amp == 0:
        return 0.0, np.inf
    grad = coeffs / amp
    return amp, float(np.sqrt(grad @ cov @ grad))


def sweet(time: np.ndarray, flux: np.ndarray, period: float, epoch: float, duration: float) -> dict:
    keep = np.isfinite(time) & np.isfinite(flux)
    time, flux = time[keep], flux[keep]
    oot = ~mark_transit_cadences(time, period, epoch, duration)
    flux = flux - np.median(flux[oot])
    out = {}
    for label, per in (("half", period / 2), ("period", period), ("twice", 2 * period)):
        phase = np.fmod(time - epoch + per, per)
        amp, err = _sine_amplitude(phase[oot], flux[oot], per)
        out[f"sweet_{label}_sigma"] = amp / err if np.isfinite(err) and err > 0 else 0.0
    out["sweet_fail"] = bool(max(out[k] for k in out) > FAIL_SIGMA)
    return out
