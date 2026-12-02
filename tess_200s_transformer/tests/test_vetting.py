"""Tests of the vetting tests on synthetic light curves. Run with: python -m pytest tests"""
from __future__ import annotations

import shutil
import sys
from pathlib import Path

import numpy as np
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from planetfinder.dave.centroids import centroid_vet, gaussian_prf_model, per_transit_centroids  # noqa: E402
from planetfinder.dave.modshift import robovet, run_modshift  # noqa: E402
from planetfinder.dave.sweet import sweet  # noqa: E402
from planetfinder.vetting import (bls_search, event_coverage, partial_transit_mask,  # noqa: E402
                                  planet_radius_rj)

PERIOD, EPOCH, DURATION = 3.3, 1901.2, 0.12


def light_curve(seed: int = 0):
    time = np.arange(1900, 1927, 200 / 86400)
    phase = ((time - EPOCH + 0.5 * PERIOD) % PERIOD) - 0.5 * PERIOD
    in_transit = np.abs(phase) < DURATION / 2
    secondary = np.abs(((time - EPOCH) % PERIOD) - 0.5 * PERIOD) < DURATION / 2
    odd = in_transit & (np.round((time - EPOCH) / PERIOD) % 2 == 1)
    noise = np.random.default_rng(seed).normal(0, 0.002, time.size)
    return time, in_transit, secondary, odd, noise


needs_gpp = pytest.mark.skipif(shutil.which("g++") is None, reason="g++ is needed for modshift")


@needs_gpp
@pytest.mark.parametrize("case, expected", [("planet", "candidate"), ("secondary", "SIG_SEC_IN_MODEL_SHIFT"),
                                            ("odd_even", "ODD_EVEN_DIFF")])
def test_modshift_robovet(case, expected):
    time, in_transit, secondary, odd, noise = light_curve()
    model = np.where(in_transit, -0.005, 0.0)
    extra = {"planet": 0.0, "secondary": np.where(secondary, -0.002, 0.0), "odd_even": np.where(odd, -0.004, 0.0)}[case]
    verdict = robovet(run_modshift(time, model + extra + noise, model, PERIOD, EPOCH))
    if expected == "candidate":
        assert verdict["disposition"] == "candidate"
    else:
        assert verdict["disposition"] == "false positive" and expected in verdict["reasons"]


def test_sweet_flags_sinusoidal_variability():
    time, _, _, _, noise = light_curve()
    assert not sweet(time, noise, PERIOD, EPOCH, DURATION)["sweet_fail"]
    variable = noise + 0.004 * np.sin(2 * np.pi * (time - EPOCH) / PERIOD)
    assert sweet(time, variable, PERIOD, EPOCH, DURATION)["sweet_fail"]


@pytest.mark.parametrize("on_target", [True, False])
def test_difference_image_centroids(on_target):
    time, in_transit, _, _, _ = light_curve()
    rng = np.random.default_rng(1)
    shape = (11, 11)
    target = gaussian_prf_model(shape, [5.5, 5.5, 0.5, 1e5, 0])
    neighbour = gaussian_prf_model(shape, [8.5, 3.5, 0.5, 3e5, 0])   # brighter than the target
    dip = np.where(in_transit, 0.01, 0.0)[:, None, None]
    cube = (target * (1 - dip) + neighbour) if on_target else (target + neighbour * (1 - dip))
    cube = cube + 100 + rng.normal(0, 30, (time.size,) + shape)
    centroids = per_transit_centroids(time, cube, PERIOD, EPOCH, DURATION)
    verdict = centroid_vet(centroids["results"], target=(5.5, 5.5))
    assert verdict["n_transits_with_centroids"] >= 6
    assert verdict["centroid_fail"] is (not on_target)


def test_bls_recovers_period():
    time, in_transit, _, _, noise = light_curve()
    flux = np.where(in_transit, -0.004, 0.0) + noise
    result = bls_search(time, flux, np.full_like(time, 0.002))
    assert abs(result["period"] - PERIOD) < 0.01
    assert result["n_transits"] >= 7 and result["rest_snr"] > 5


def test_partial_transits_and_edges():
    time, _, _, _, _ = light_curve()
    cut = time > EPOCH + 0.01                       # first transit loses its ingress
    mask = partial_transit_mask(time[cut], PERIOD, EPOCH, DURATION)
    assert mask.any() and not mask[np.abs(time[cut] - (EPOCH + PERIOD)) < DURATION].any()
    coverage = event_coverage(time[cut], EPOCH, DURATION)
    assert coverage["coverage_before"] < 0.75 and coverage["coverage_after"] > 0.9


def test_planet_radius_formula():
    # Jupiter-size planet on the Sun: depth 1% gives r_p = 0.1 R_sun = 0.973 R_J.
    assert planet_radius_rj(0.01, {"rad": 1.0, "contratio": 0.0}) == pytest.approx(0.9731)
    assert planet_radius_rj(0.01, {"rad": 1.0, "contratio": 1.0}) == pytest.approx(0.9731 * np.sqrt(2))
    assert planet_radius_rj(0.01, {"rad": np.nan, "gaia_rad": 2.0, "contratio": np.nan}) == pytest.approx(1.9462)
