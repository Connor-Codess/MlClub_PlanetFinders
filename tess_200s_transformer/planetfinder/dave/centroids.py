"""DAVE's per-transit difference-image centroid test.

Ported from tessPipeline/pertransitcentroids.py, diffimg/fastpsffit.py, misc/covar.py and the
centroid part of tessPipeline.dispositionTask. Two changes for TESS-SPOC data: cadences with a
nonzero quality flag are blanked (NaN) instead of removed, so cadence indices stay contiguous in
time, and each image is the mean over its valid cadences times the window length (the sum DAVE
uses when no cadence is missing). A transit is skipped if fewer than half of the cadences in any of
its before, during or after windows are valid. For a stable fit on summed TESS images (values of
order 1e6), each image is scaled to unit peak before fitting and the Gaussian width is kept above
a floor; with DAVE's raw settings the fit collapses onto pixel corners. As in DAVE, every transit's
centroids are kept even when a fit does not report convergence; the number of such fits is
returned.

Reference position. DAVE measures the shift of the difference-image centroid from the centroid of
the out-of-transit image, fitted with a single Gaussian over the whole stamp. In a crowded TESS
stamp that fit lands on the brightest star, which is often a neighbour, so a transit on the target
looks like a 3-6 pixel offset. Here the reference is the target's catalog position in the stamp
(from the target pixel file's WCS), as in the SPOC and Kepler data validation, and DAVE's offset
probability is computed on the per-transit offsets from that position. A significant offset
(probability > 0.99, DAVE's threshold) only fails if it is also larger than MIN_OFFSET_PIXELS,
so a sub-pixel WCS or PRF-model error cannot fail a bright target on its own. DAVE's original
out-of-transit offset is still reported.
"""
from __future__ import annotations

import numpy as np
from scipy.optimize import minimize
from scipy.special import erf
from scipy.stats import chi2

MIN_PROBABILITY_FOR_FAIL = 0.99   # dispositionTask: minProbForFail
MIN_OFFSET_PIXELS = 0.5           # about 10 arcsec; see the module docstring
MIN_SIGMA = 0.25                  # floor on the Gaussian width parameter


def mark_transit_cadences(time: np.ndarray, period: float, epoch: float, duration: float) -> np.ndarray:
    """True for cadences within half a duration of a transit centre (kplrfits.markTransitCadences)."""
    finite = np.isfinite(time)
    first = np.floor((np.min(time[finite]) - epoch) / period)
    last = np.ceil((np.max(time[finite]) - epoch) / period)
    centres = epoch + period * np.arange(first, last + 1)
    mark = np.zeros(len(time), dtype=bool)
    for centre in centres:
        mark |= np.abs(np.where(finite, time, 1e99) - centre) < 0.5 * duration
    return mark


def plateau(mask: np.ndarray) -> np.ndarray:
    """[start, end) index pairs of the runs of True in mask (misc/plateau.py)."""
    padded = np.r_[False, mask.astype(bool), False].astype(int)
    edges = np.flatnonzero(np.diff(padded))
    return edges.reshape(-1, 2)


def _window_image(cube: np.ndarray, start: int, end: int):
    if start < 0 or end > len(cube) or end <= start:
        return None
    window = cube[start:end]
    valid = np.isfinite(window).all(axis=(1, 2))
    if valid.sum() < 0.5 * (end - start):
        return None
    return window[valid].mean(axis=0) * (end - start)


def difference_image(cube: np.ndarray, transit: np.ndarray, offset_cadences: int = 3):
    """Before, after and difference images for one transit (generateDiffImg)."""
    duration = transit[1] - transit[0]
    before = _window_image(cube, transit[0] - duration - offset_cadences, transit[1] - duration - offset_cadences)
    during = _window_image(cube, transit[0], transit[1])
    after = _window_image(cube, transit[0] + duration + offset_cadences, transit[1] + duration + offset_cadences)
    if before is None or during is None or after is None:
        return None
    return before, after, 0.5 * (before + after) - during


def _phi(z):
    return 0.5 * (1 + erf(z / np.sqrt(2)))


def gaussian_prf_model(shape: tuple, params) -> np.ndarray:
    """Pixel-integrated symmetric Gaussian plus sky (fastpsffit.analytic_gaussian_integral)."""
    col0, row0, sigma, flux, sky = params
    rows, cols = np.mgrid[:shape[0], :shape[1]]
    model = flux * (_phi(0.5 * (cols + 1 - col0) / sigma) - _phi(0.5 * (cols - col0) / sigma))
    model *= _phi(0.5 * (rows + 1 - row0) / sigma) - _phi(0.5 * (rows - row0) / sigma)
    return model + sky


def fit_gaussian_prf(image: np.ndarray):
    """Nelder-Mead fit of gaussian_prf_model, starting at the brightest pixel (pickInitialGuess)."""
    image = np.nan_to_num(image)
    scale = np.max(np.abs(image))
    image = image / scale if scale > 0 else image
    r0, c0 = np.unravel_index(np.argmax(image), image.shape)
    guess = [c0 + 0.5, r0 + 0.5, 0.5 - MIN_SIGMA, np.max(image), np.median(image)]

    def cost(p):
        params = [p[0], p[1], abs(p[2]) + MIN_SIGMA, p[3], p[4]]
        return np.sqrt(np.sum((image - gaussian_prf_model(image.shape, params)) ** 2))

    return minimize(cost, guess, method="Nelder-Mead",
                    options={"maxiter": 5000, "maxfev": 5000, "xatol": 1e-4, "fatol": 1e-8})


def per_transit_centroids(time: np.ndarray, cube: np.ndarray, period: float, epoch: float,
                          duration: float) -> dict:
    """Centroids (col, row) of the before, difference and after images of every usable transit.

    Returns rows of [before_col, before_row, diff_col, diff_row, after_col, after_row], the same
    layout as DAVE's measurePerTransitCentroids, plus the images of the deepest usable transit
    for plotting.
    """
    finite = np.isfinite(time)
    time, cube = time[finite], cube[finite]
    transits = plateau(mark_transit_cadences(time, period, epoch, duration))
    rows, images, unconverged = [], None, 0
    for transit in transits:
        result = difference_image(cube, transit)
        if result is None:
            continue
        before, after, diff = result
        fits = [fit_gaussian_prf(img) for img in (before, diff, after)]
        unconverged += int(not all(f.success for f in fits))
        rows.append(np.r_[fits[0].x[:2], fits[1].x[:2], fits[2].x[:2]])
        depth = np.nansum(diff)
        if images is None or depth > images["depth"]:
            images = {"before": before, "after": after, "diff": diff, "depth": depth,
                      "before_fit": fits[0].x[:2], "diff_fit": fits[1].x[:2], "after_fit": fits[2].x[:2]}
    return {"results": np.array(rows).reshape(-1, 6), "images": images, "n_transits": len(transits),
            "n_unconverged_fits": unconverged}


def probability_of_offset(x: np.ndarray, y: np.ndarray):
    """Probability that the mean offset is inconsistent with zero (covar.computeProbabilityOfObservedOffset).

    DAVE accepts two transits, but the covariance of two points in two dimensions is singular (one
    eigenvalue is zero), which makes any offset look infinitely significant. Three are required here.
    """
    if len(x) < 3:
        raise ValueError("need at least three transits to compute the probability of an offset")
    mu = np.array([np.mean(x), np.mean(y)])
    cov = np.cov(x, y) / np.sqrt(len(x))
    eigenvalues, eigenvectors = np.linalg.eigh(cov)
    if eigenvalues.min() <= 0:
        raise ValueError("the per-transit centroids are degenerate")
    offset = np.array([np.dot(-mu, eigenvectors[:, 0]), np.dot(-mu, eigenvectors[:, 1])])
    s = np.sum((offset / np.sqrt(eigenvalues)) ** 2)
    return float(chi2.cdf(s, 2)), float(s)


def centroid_vet(centroids: np.ndarray, target=None) -> dict:
    """Centroid disposition from per-transit centroids.

    With `target` (col, row), offsets are measured from the target's catalog position; without it,
    from the mean of the before and after centroids, as DAVE does. Fails if the offset probability
    exceeds 0.99 and the mean offset exceeds MIN_OFFSET_PIXELS.
    """
    out = {"n_transits_with_centroids": int(len(centroids)), "probability_of_offset": np.nan,
           "chi2_of_offset": np.nan, "mean_offset_pixels": np.nan, "dave_oot_offset_pixels": np.nan,
           "centroid_fail": False, "warning": ""}
    if not len(centroids):
        out["warning"] = "no usable transits in the pixel data"
        return out
    oot_col = centroids[:, [0, 4]].mean(axis=1)
    oot_row = centroids[:, [1, 5]].mean(axis=1)
    out["dave_oot_offset_pixels"] = float(np.hypot(np.mean(oot_col - centroids[:, 2]),
                                                   np.mean(oot_row - centroids[:, 3])))
    ref_col, ref_row = (target[0], target[1]) if target is not None else (oot_col, oot_row)
    d_col, d_row = ref_col - centroids[:, 2], ref_row - centroids[:, 3]
    out["mean_offset_pixels"] = float(np.hypot(d_col.mean(), d_row.mean()))
    try:
        prob, s = probability_of_offset(d_col, d_row)
        out["probability_of_offset"], out["chi2_of_offset"] = prob, s
        out["centroid_fail"] = bool(np.isfinite(prob) and prob > MIN_PROBABILITY_FOR_FAIL
                                    and out["mean_offset_pixels"] > MIN_OFFSET_PIXELS)
    except (ValueError, np.linalg.LinAlgError) as exc:
        out["warning"] = f"probability not computed: {exc}"
    return out
