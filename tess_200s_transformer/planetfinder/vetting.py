"""Vet model candidates the way Salinas et al. (2025, Section 6) did.

Multi-transit signals (two or more transits in a sector):
    1. BLS on each flagged sector for period, epoch, duration and depth.
    2. Planet radius r_p = r_* sqrt(d (c + 1)) from the TIC stellar radius (Gaia DR3 when the TIC
       has none) and contamination ratio c; above 1.8 Jupiter radii is rejected.
    3. DAVE's tests (planetfinder.dave): model-shift with RoboVet (secondary eclipse, odd/even,
       transit-likeness) and per-transit difference-image centroids. A failure in any sector
       rejects the star. DAVE's SWEET variability test is reported for the review but does not
       reject, since the paper lists DAVE's checks as secondary, centroid and odd/even. Transits
       cut by a gap or the sector edge are left out of the tests.
    4. The survivors get a review page for human vetting.

Single-transit signals (one transit in every flagged sector):
    1. The deepest single box-shaped dip (BLS at a period longer than the sector).
    2. The same radius cut.
    3. Source check: DAVE's difference-image test needs two or more transits, so the flux-weighted
       centroid shift during the dip is used instead. The shift divided by the fractional depth
       estimates how far the dimming source is from the target; the star fails if that distance
       exceeds one TESS pixel (21 arcsec) and the shift is significant (probability above 0.99,
       the threshold DAVE uses for multi-transit centroids).
    4. Gaia DR3 radial-velocity error above 2 km/s is rejected (stars without a Gaia RV are kept).
    5. The star's other sectors are searched for more dips of similar depth and duration.
    The dip must be fully covered by data, with data on both sides: a "dip" against a gap or the
    sector edge is usually a ramp in the photometry (the paper removed these by eye).

The paper picked single transits by eye. Here a sector counts as multi-transit when BLS finds two or
more transits at signal-to-noise MIN_SNR, at least two of them fully covered by data (dips that
start right after a gap are usually photometry ramps), and the transits other than the deepest add up to
MIN_REST_SNR on their own; otherwise BLS has paired one real dip with noise, and the sector goes
to the single-transit track. A star with no dip at MIN_SNR in any flagged sector is rejected as
noise.
"""
from __future__ import annotations

import io
import json
import traceback

import numpy as np
import pandas as pd
from scipy.optimize import least_squares
from scipy.stats import chi2

from planetfinder.dave.centroids import centroid_vet, mark_transit_cadences, per_transit_centroids
from planetfinder.dave.modshift import robovet, run_modshift
from planetfinder.dave.sweet import sweet
from planetfinder.mast import BUCKET, lc_key, s3_client

R_SUN_IN_R_JUP = 9.731
MAX_RADIUS_RJ = 1.8
MAX_RV_ERROR_KMS = 2.0
MIN_SNR = 7.0
MIN_REST_SNR = 5.0
MAX_DEPTH = 0.5            # deeper than 50% cannot be a planet in front of a normal star
MAX_POINT_SCATTER = 0.25   # per-cadence scatter above 25% of the flux: noise, not a usable light curve
MIN_PERIOD = 0.5
BLS_DURATIONS = np.array([0.03, 0.05, 0.08, 0.12, 0.17, 0.25, 0.35])
SINGLE_DURATIONS = np.array([0.05, 0.08, 0.12, 0.17, 0.25, 0.35, 0.5])
DETREND_WINDOW_DAYS = 1.0
SINGLE_DETREND_WINDOW_DAYS = 2.0


# ---------------------------------------------------------------------------------------------
# Data
# ---------------------------------------------------------------------------------------------
def tp_key(tic: int, sector: int) -> str:
    return lc_key(tic, sector).replace("_lc.fits", "_tp.fits")


def _read_fits(key: str):
    from astropy.io import fits
    body = s3_client().get_object(Bucket=BUCKET, Key=key)["Body"].read()
    return fits.open(io.BytesIO(body), memmap=False)


def load_lightcurve(tic: int, sector: int) -> dict:
    """Quality-zero cadences of a TESS-SPOC light curve, flux normalized to its median."""
    with _read_fits(lc_key(tic, sector)) as hdul:
        d = hdul["LIGHTCURVE"].data
        time = np.asarray(d["TIME"], dtype=float)
        flux = np.asarray(d["PDCSAP_FLUX"], dtype=float)
        err = np.asarray(d["PDCSAP_FLUX_ERR"], dtype=float)
        col = np.asarray(d["MOM_CENTR1"], dtype=float)
        row = np.asarray(d["MOM_CENTR2"], dtype=float)
        quality = np.asarray(d["QUALITY"])
    keep = (quality == 0) & np.isfinite(time) & np.isfinite(flux) & np.isfinite(err) & (err > 0)
    median = np.median(flux[keep])
    return {"sector": sector, "time": time[keep], "flux": flux[keep] / median, "err": err[keep] / median,
            "col": col[keep], "row": row[keep]}


def sectors_on_mast(tic: int, sectors=range(1, 100)) -> list[int]:
    """Every sector with a TESS-SPOC light curve of this star (1800 s, 600 s or 200 s cadence)."""
    from concurrent.futures import ThreadPoolExecutor

    def exists(sector):
        try:
            s3_client().head_object(Bucket=BUCKET, Key=lc_key(tic, sector))
            return sector
        except Exception:
            return None

    with ThreadPoolExecutor(max_workers=16) as pool:
        return [s for s in pool.map(exists, sectors) if s is not None]


def load_pixels(tic: int, sector: int):
    """Time, pixel cube and target position of a target pixel file.

    Cadences with a quality flag are set to NaN. The target position (col, row) is in the
    coordinates of planetfinder.dave.centroids, where pixel i spans [i, i + 1).
    """
    from astropy.wcs import WCS
    with _read_fits(tp_key(tic, sector)) as hdul:
        d = hdul["PIXELS"].data
        time = np.asarray(d["TIME"], dtype=float)
        cube = np.asarray(d["FLUX"], dtype=float)
        quality = np.asarray(d["QUALITY"])
        header = hdul[0].header
        wcs = WCS(hdul["APERTURE"].header)
        col, row = wcs.all_world2pix([[header["RA_OBJ"], header["DEC_OBJ"]]], 0)[0]
    cube[quality != 0] = np.nan
    return time, cube, (float(col) + 0.5, float(row) + 0.5)


def detrend(time: np.ndarray, flux: np.ndarray, window_days: float, mask=None) -> np.ndarray:
    """Fractional flux (zero out of transit) after dividing by a centred running median.

    Cadences in `mask` (known transits) are left out of the running median, so the trend is not
    pulled down around a transit.
    """
    values = np.where(mask, np.nan, flux) if mask is not None else flux
    series = pd.Series(values, index=pd.to_timedelta(time - time[0], unit="D"))
    trend = series.rolling(pd.Timedelta(days=window_days), center=True, min_periods=1).median()
    trend = trend.interpolate(limit_direction="both").to_numpy()
    detrended = flux / trend - 1
    scatter = 1.4826 * np.median(np.abs(detrended - np.median(detrended)))
    detrended[detrended > 5 * scatter] = np.nan          # upward outliers only; transits are dips
    return detrended


# ---------------------------------------------------------------------------------------------
# Transit search and model
# ---------------------------------------------------------------------------------------------
def _finite(*arrays):
    keep = np.all([np.isfinite(a) for a in arrays], axis=0)
    return [a[keep] for a in arrays]


def transits_observed(time: np.ndarray, period: float, epoch: float, duration: float,
                      cadence_days: float = 200 / 86400) -> int:
    """Transits with at least half of their expected cadences present."""
    n = np.round((time - epoch) / period)
    in_transit = np.abs(time - (epoch + n * period)) < duration / 2
    counts = pd.Series(n[in_transit]).value_counts()
    return int((counts >= 0.5 * duration / cadence_days).sum())


def full_transits(time: np.ndarray, period: float, epoch: float, duration: float,
                  min_coverage: float = 0.9) -> int:
    """Transits with data over at least min_coverage of one duration either side of the centre."""
    cadence = float(np.median(np.diff(time))) if len(time) > 1 else 200 / 86400
    n = np.round((time - epoch) / period)
    window = np.abs(time - (epoch + n * period)) < duration
    counts = pd.Series(n[window]).value_counts()
    return int((counts >= min_coverage * 2 * duration / cadence).sum())


def snr_without_deepest(time: np.ndarray, flux: np.ndarray, period: float, epoch: float,
                        duration: float) -> float:
    """Depth signal-to-noise of all transits except the deepest one."""
    n = np.round((time - epoch) / period)
    inside = np.abs(time - (epoch + n * period)) < duration / 2
    if inside.sum() < 3:
        return 0.0
    depths = pd.Series(-flux[inside]).groupby(n[inside]).mean()
    rest = inside & (n != depths.idxmax())
    if rest.sum() < 3:
        return 0.0
    baseline = np.median(flux[~inside])
    noise = 1.4826 * np.median(np.abs(flux[~inside] - baseline))
    return float((baseline - np.mean(flux[rest])) / (noise / np.sqrt(rest.sum()))) if noise > 0 else 0.0


def bin_light_curve(time: np.ndarray, flux: np.ndarray, err: np.ndarray, width_days: float):
    """Inverse-variance weighted bins, used to speed up the BLS period search."""
    k = np.floor((time - time[0]) / width_days).astype(int)
    w = 1 / err ** 2
    total = np.bincount(k, w)
    keep = total > 0
    return (np.bincount(k, time * w)[keep] / total[keep], np.bincount(k, flux * w)[keep] / total[keep],
            1 / np.sqrt(total[keep]))


def bls_search(time: np.ndarray, flux: np.ndarray, err: np.ndarray) -> dict:
    """BLS period search.

    The period grid is searched on 10-minute bins (the shortest trial duration is 43 minutes) with
    astropy's grid spacing doubled, which keeps the accumulated phase error under half the shortest
    duration across a sector; the depth, SNR and transit counts are then measured on the unbinned data.
    """
    from astropy.timeseries import BoxLeastSquares
    time, flux, err = _finite(time, flux, err)
    span = time.max() - time.min()
    tb, fb, eb = bin_light_curve(time, flux, err, 10 / 1440)
    search = BoxLeastSquares(tb, fb, dy=eb)
    periods = search.autoperiod(BLS_DURATIONS, minimum_period=MIN_PERIOD, maximum_period=span / 2,
                                frequency_factor=2.0)
    power = search.power(periods, BLS_DURATIONS, objective="snr")
    best = int(np.nanargmax(power.power))
    period, epoch, duration = float(power.period[best]), float(power.transit_time[best]), float(power.duration[best])
    stats = BoxLeastSquares(time, flux, dy=err).compute_stats(period, duration, epoch)
    depth, depth_err = (float(v) for v in stats["depth"])
    return {"period": period, "epoch": epoch, "duration": duration, "depth": depth,
            "snr": depth / depth_err if depth_err > 0 else 0.0,
            "n_transits": transits_observed(time, period, epoch, duration),
            "n_full_transits": full_transits(time, period, epoch, duration),
            "rest_snr": snr_without_deepest(time, flux, period, epoch, duration),
            "periodogram": (np.asarray(power.period), np.asarray(power.power))}


MIN_EVENT_COVERAGE = 0.75


def event_coverage(time: np.ndarray, epoch: float, duration: float, cadence_days=None) -> dict:
    """Fraction of expected cadences present during a dip and right before and after it.

    The shoulders are the half duration (at least one hour) just outside the dip. A dip that starts
    at a data gap has no baseline before ingress, which is how photometry ramps after gaps look.
    """
    if cadence_days is None:
        cadence_days = float(np.median(np.diff(time))) if len(time) > 1 else 200 / 86400
    shoulder = max(duration / 2, 1 / 24)
    during = np.abs(time - epoch) < duration / 2
    before = (time > epoch - duration / 2 - shoulder) & (time <= epoch - duration / 2)
    after = (time >= epoch + duration / 2) & (time < epoch + duration / 2 + shoulder)
    return {"coverage_during": float(during.sum() * cadence_days / duration),
            "coverage_before": float(before.sum() * cadence_days / shoulder),
            "coverage_after": float(after.sum() * cadence_days / shoulder)}


def fully_covered(coverage: dict) -> bool:
    return min(coverage["coverage_during"], coverage["coverage_before"], coverage["coverage_after"]) >= MIN_EVENT_COVERAGE


def single_event(time: np.ndarray, flux: np.ndarray, err: np.ndarray, durations=SINGLE_DURATIONS) -> dict:
    """Deepest single box-shaped dip: BLS at one period longer than the data span."""
    from astropy.timeseries import BoxLeastSquares
    time, flux, err = _finite(time, flux, err)
    if len(time) < 100:
        return {"epoch": np.nan, "duration": np.nan, "depth": 0.0, "snr": 0.0}
    period = 1.5 * (time.max() - time.min())
    bls = BoxLeastSquares(time, flux, dy=err)
    power = bls.power([period], np.atleast_1d(durations), objective="snr")
    epoch, duration = float(power.transit_time[0]), float(power.duration[0])
    in_transit = np.abs(time - epoch) < duration / 2
    if in_transit.sum() < 3:
        return {"epoch": epoch, "duration": duration, "depth": 0.0, "snr": 0.0}
    depth = float(np.mean(flux[~in_transit]) - np.mean(flux[in_transit]))
    noise = 1.4826 * np.median(np.abs(flux - np.median(flux)))
    snr = depth / (noise / np.sqrt(in_transit.sum())) if noise > 0 else 0.0
    return {"epoch": epoch, "duration": duration, "depth": depth, "snr": float(snr)}


def trapezoid(time: np.ndarray, period: float, epoch: float, duration: float, ingress_frac: float,
              depth: float) -> np.ndarray:
    """Fractional trapezoid transit model: zero out of transit, -depth at the bottom."""
    dt = np.abs(((time - epoch + 0.5 * period) % period) - 0.5 * period)
    half, ingress = duration / 2, max(ingress_frac, 1e-3) * duration
    model = np.where(dt <= half - ingress, -depth, -depth * (half - dt) / ingress)
    return np.where(dt >= half, 0.0, model)


def fit_trapezoid(time: np.ndarray, flux: np.ndarray, err: np.ndarray, period: float, epoch: float,
                  duration: float, depth: float) -> dict:
    """Least-squares trapezoid fit near transit, starting from the BLS solution (DAVE's trapFit step)."""
    time, flux, err = _finite(time, flux, err)
    dt = np.abs(((time - epoch + 0.5 * period) % period) - 0.5 * period)
    near = dt < 3 * duration
    t, f, e = time[near], flux[near], err[near]

    def residual(p):
        return (f - trapezoid(t, period, p[0], p[1], p[2], p[3])) / e

    start = [epoch, duration, 0.2, max(depth, 1e-6)]
    lower = [epoch - duration / 2, duration / 3, 0.0, 0.0]
    upper = [epoch + duration / 2, min(3 * duration, period / 2), 0.5, 1.0]
    fit = least_squares(residual, start, bounds=(lower, upper))
    epoch, duration, ingress, depth = (float(v) for v in fit.x)
    return {"epoch": epoch, "duration": duration, "ingress_frac": ingress, "depth": depth}


# ---------------------------------------------------------------------------------------------
# Stellar parameters
# ---------------------------------------------------------------------------------------------
def planet_radius_rj(depth: float, star: dict):
    """r_p = r_* sqrt(d (c + 1)) in Jupiter radii (Salinas et al. 2025, Section 6.1)."""
    r_star = star.get("rad")
    if not np.isfinite(r_star or np.nan):
        r_star = star.get("gaia_rad")
    if not np.isfinite(r_star or np.nan) or depth <= 0:
        return np.nan
    c = star.get("contratio")
    c = c if np.isfinite(c if c is not None else np.nan) else 0.0
    return float(r_star * np.sqrt(depth * (c + 1)) * R_SUN_IN_R_JUP)


def stellar_parameters(tics: list[int], log=print, with_gaia: bool = True) -> pd.DataFrame:
    """TIC radius and contamination, plus Gaia DR3 RV error and radius, one row per TIC.

    gaia_checked records whether the Gaia lookup succeeded for a star, so a failed lookup can be
    retried later with add_gaia_parameters.
    """
    from astroquery.mast import Catalogs
    frames = []
    for start in range(0, len(tics), 500):
        t = Catalogs.query_criteria(catalog="Tic", ID=[int(x) for x in tics[start:start + 500]])
        frame = pd.DataFrame({c: np.asarray(t[c]) for c in ("ID", "ra", "dec", "Tmag", "Teff", "logg", "mass",
                                                             "rad", "contratio", "GAIA", "GAIAmag")})
        frames.append(frame)
    stars = pd.concat(frames, ignore_index=True).rename(columns={"ID": "tic_id"})
    stars["tic_id"] = stars.tic_id.astype("int64")
    for c in ("ra", "dec", "Tmag", "Teff", "logg", "mass", "rad", "contratio", "GAIAmag"):
        stars[c] = pd.to_numeric(stars[c], errors="coerce")
    stars["GAIA"] = stars.GAIA.astype(str)
    stars = stars.drop_duplicates("tic_id").set_index("tic_id")
    stars["gaia_checked"] = False
    stars["gaia_rv_error"] = np.nan
    stars["gaia_rad"] = np.nan
    stars["gaia_dr3_source"] = ""
    return add_gaia_parameters(stars, log=log) if with_gaia else stars


def add_gaia_parameters(stars: pd.DataFrame, log=print, workers: int = 8) -> pd.DataFrame:
    """Fill in the Gaia DR3 columns for rows with gaia_checked False; updates and returns `stars`."""
    from concurrent.futures import ThreadPoolExecutor
    todo = stars[~stars.gaia_checked.astype(bool) & stars.ra.notna() & stars.dec.notna()]
    if not len(todo):
        return stars
    # The VizieR mirror takes about a second per position and cuts requests off at 60 s,
    # so positions go in small batches, several at a time.
    chunks = [todo.iloc[i:i + 20] for i in range(0, len(todo), 20)]
    log(f"  Gaia DR3 lookup for {len(todo):,} stars in {len(chunks)} batches")
    failed = 0
    with ThreadPoolExecutor(max_workers=workers) as pool:
        for i, (chunk, result) in enumerate(zip(chunks, pool.map(_gaia_chunk_or_none, chunks)), 1):
            if i % 5 == 0 or i == len(chunks):
                log(f"    Gaia batch {i}/{len(chunks)}")
            if result is None:
                failed += len(chunk)
                continue
            for column in ("gaia_rv_error", "gaia_rad", "gaia_dr3_source"):
                if column in result:
                    stars.loc[result.index, column] = result[column]
            stars.loc[chunk.index, "gaia_checked"] = True
    if failed:
        log(f"  Gaia DR3 lookup failed for {failed:,} stars; rerun to retry them. Until then the RV-error "
            "cut and the Gaia radius fallback do not apply to them.")
    return stars


def _gaia_chunk_or_none(chunk: pd.DataFrame):
    try:
        return gaia_parameters(chunk)
    except Exception:
        return None


def gaia_parameters(stars: pd.DataFrame, radius_arcsec: float = 3.0) -> pd.DataFrame:
    """Gaia DR3 RV error and radius per TIC.

    TIC v8.2 lists Gaia DR2 source IDs, which sometimes changed in DR3, so the DR3 source is the
    one with the TIC's Gaia ID if present, else the nearest within radius_arcsec whose G magnitude
    is within one magnitude of the TIC's.
    """
    from astropy import units as u
    from astropy.coordinates import SkyCoord
    from planetfinder.crossmatch import VIZIER_SERVERS, _vizier, _with_mirrors

    chunk = stars.dropna(subset=["ra", "dec"])
    coords = SkyCoord(chunk.ra.to_numpy(), chunk.dec.to_numpy(), unit="deg")
    tables = {}
    for catalog, columns in (("I/355/gaiadr3", ["Source", "e_RV", "Gmag", "+_r"]),
                             ("I/355/paramp", ["Source", "Rad", "Rad-Flame", "+_r"])):
        result = _with_mirrors("vizier", VIZIER_SERVERS, lambda server: _vizier(
            server, row_limit=-1, columns=columns, timeout=90).query_region(
                coords, radius=radius_arcsec * u.arcsec, catalog=catalog), attempts=2)
        tables[catalog] = result[catalog].to_pandas() if catalog in result.keys() else pd.DataFrame()
    main, params = tables["I/355/gaiadr3"], tables["I/355/paramp"]
    if not len(main):
        return pd.DataFrame(columns=["gaia_dr3_source", "gaia_rv_error", "gaia_rad"])
    main["tic_id"] = chunk.index.to_numpy()[main["_q"].to_numpy() - 1]
    main["exact"] = main.Source.astype(str) == main.tic_id.map(chunk.GAIA.astype(str))
    main["close_mag"] = (main.Gmag - main.tic_id.map(chunk.GAIAmag)).abs() <= 1.0
    main = main[main.exact | main.close_mag].sort_values(["exact", "_r"], ascending=[False, True])
    main = main.drop_duplicates("tic_id")
    if len(params):
        params = params.drop_duplicates("Source").set_index("Source")
        flame = pd.to_numeric(main.Source.map(params["Rad-Flame"]), errors="coerce")
        main["gaia_rad"] = flame.fillna(pd.to_numeric(main.Source.map(params["Rad"]), errors="coerce"))
    else:
        main["gaia_rad"] = np.nan
    return pd.DataFrame({"gaia_dr3_source": main.Source.astype(str).to_numpy(),
                         "gaia_rv_error": pd.to_numeric(main.e_RV, errors="coerce").to_numpy(),
                         "gaia_rad": main.gaia_rad.to_numpy()}, index=pd.Index(main.tic_id, name="tic_id"))


# ---------------------------------------------------------------------------------------------
# Tests
# ---------------------------------------------------------------------------------------------
MAX_SOURCE_OFFSET_PIXELS = 1.0


def flux_weighted_centroid_shift(lc: dict, epoch: float, duration: float, depth: float) -> dict:
    """Shift of the flux-weighted centroid during a single dip, the probability it is real, and
    the implied distance of the dimming source from the target (shift * (1 - d) / d)."""
    t = lc["time"]
    near = np.abs(t - epoch) < 3 * duration
    inside = np.abs(t - epoch) < duration / 2
    outside = near & ~inside
    if inside.sum() < 3 or outside.sum() < 10 or depth <= 0:
        return {"shift_pixels": np.nan, "shift_probability": np.nan, "source_offset_pixels": np.nan}
    shifts, chi = [], 0.0
    for axis in ("col", "row"):
        values = lc[axis]
        shift = np.nanmean(values[inside]) - np.nanmean(values[outside])
        sigma = np.nanstd(values[outside]) * np.sqrt(1 / inside.sum() + 1 / outside.sum())
        shifts.append(shift)
        chi += (shift / sigma) ** 2 if sigma > 0 else 0.0
    shift = float(np.hypot(*shifts))
    return {"shift_pixels": shift, "shift_probability": float(chi2.cdf(chi, 2)),
            "source_offset_pixels": shift * (1 - depth) / depth}


def partial_transit_mask(time: np.ndarray, period: float, epoch: float, duration: float,
                         cadence_days: float = 200 / 86400, min_coverage: float = 0.9) -> np.ndarray:
    """True for cadences near transits that are less than min_coverage covered by data.

    A transit cut by a data gap or the sector edge has a biased depth (and an edge-affected trend),
    which shows up as a false odd/even difference, so those transits are left out of the tests.
    """
    n = np.round((time - epoch) / period)
    dt = np.abs(time - (epoch + n * period))
    window = dt < duration                      # one duration either side of the centre
    counts = pd.Series(n[window]).value_counts()
    partial = counts.index[counts < min_coverage * 2 * duration / cadence_days]
    return np.isin(n, partial) & (dt < 1.5 * duration)


def vet_multi_sector(tic: int, lc: dict, search: dict, with_pixels: bool) -> dict:
    """DAVE's tests on one sector with two or more transits."""
    out = {"sector": lc["sector"]}
    in_transit = mark_transit_cadences(lc["time"], search["period"], search["epoch"], 2 * search["duration"])
    flux = detrend(lc["time"], lc["flux"], DETREND_WINDOW_DAYS, mask=in_transit)
    partial = partial_transit_mask(lc["time"], search["period"], search["epoch"], search["duration"])
    out["n_partial_transits_removed"] = int(len(np.unique(np.round(
        (lc["time"][partial] - search["epoch"]) / search["period"]))))
    flux = np.where(partial, np.nan, flux)
    out["_flux"] = flux
    fit = fit_trapezoid(lc["time"], flux, lc["err"], search["period"], search["epoch"], search["duration"],
                        search["depth"])
    out.update({f"fit_{k}": v for k, v in fit.items()})
    model = trapezoid(lc["time"], search["period"], fit["epoch"], fit["duration"], fit["ingress_frac"], fit["depth"])
    out["_model"] = model
    try:
        ms = run_modshift(lc["time"], flux, model, search["period"], fit["epoch"])
        out.update(ms)
        out.update({f"robovet_{k}": v for k, v in robovet(ms).items()})
    except Exception as exc:
        out["robovet_disposition"] = "not run"
        out["robovet_reasons"] = f"modshift error: {exc}"
    out.update(sweet(lc["time"], flux, search["period"], fit["epoch"], fit["duration"]))
    # The pixel file (about 30 MB) is only needed if the flux tests passed: any failure already
    # rejects the star.
    if with_pixels and out.get("robovet_disposition") != "false positive":
        try:
            time, cube, target = load_pixels(tic, lc["sector"])
            cents = per_transit_centroids(time, cube, search["period"], fit["epoch"], fit["duration"])
            out.update(centroid_vet(cents["results"], target))
            out["target_col"], out["target_row"] = target
            out["n_unconverged_centroid_fits"] = cents["n_unconverged_fits"]
            out["_images"] = cents["images"]
        except Exception as exc:
            out["warning"] = f"pixel data unavailable: {type(exc).__name__}: {exc}"
            out["centroid_fail"] = False
    reasons = []
    if out.get("robovet_disposition") == "false positive":
        reasons.append(out["robovet_reasons"])
    elif not out.get("mod_sig_pri", 0) > 0:
        # RoboVet's rules only fire on a detected primary; no primary at all means no transit.
        reasons.append("NO_PRIMARY_IN_MODSHIFT")
    # SWEET is reported for the review but does not reject: the paper describes DAVE's checks as
    # secondary eclipse, centroid shift and odd/even depth.
    if out.get("centroid_fail"):
        reasons.append(f"CENTROID_OFFSET_PROB_{out['probability_of_offset']:.3f}")
    out["sector_fail"] = bool(reasons)
    out["sector_fail_reasons"] = "---".join(reasons)
    return out


def vet_star(tic: int, flagged_sectors: list[int], observed_sectors: list[int], star: dict,
             with_pixels: bool = True) -> tuple[dict, dict]:
    """Run the vetting for one star. Returns (result row, data for the review page)."""
    result = {"tic_id": int(tic), "flagged_sectors": ",".join(map(str, flagged_sectors)), "track": "",
              "status": "", "reason": "", "rp_rj": np.nan}
    plot = {"star": star, "sectors": {}}
    try:
        searches, missing = {}, []
        for sector in flagged_sectors:
            try:
                lc = load_lightcurve(tic, sector)
            except Exception as exc:
                missing.append(f"s{sector}: {type(exc).__name__}")
                continue
            flux = detrend(lc["time"], lc["flux"], DETREND_WINDOW_DAYS)
            bls = bls_search(lc["time"], flux, lc["err"])
            multi = (bls["n_full_transits"] >= 2 and bls["snr"] >= MIN_SNR and bls["depth"] > 0
                     and bls["rest_snr"] >= MIN_REST_SNR)
            single = None if multi else single_event(
                lc["time"], detrend(lc["time"], lc["flux"], SINGLE_DETREND_WINDOW_DAYS), lc["err"])
            searches[sector] = {"lc": lc, "flux": flux, "bls": bls, "multi": multi, "single": single}

        if missing:
            result["missing_sectors"] = ", ".join(missing)
        if not searches:
            raise RuntimeError(f"no light curve could be read ({', '.join(missing)})")
        scatter = min(1.4826 * np.median(np.abs(v["lc"]["flux"] - np.median(v["lc"]["flux"])))
                      for v in searches.values())
        result["point_scatter"] = float(scatter)
        if scatter > MAX_POINT_SCATTER:
            # Stars far below the TESS limit have almost no flux, and their "dips" are noise.
            result.update(track="none", status="fail", reason=f"PHOTOMETRY_TOO_NOISY_{scatter:.2f}")
            return result, plot
        multi_sectors = [s for s, v in searches.items() if v["multi"]]
        single_sectors = [s for s, v in searches.items() if not v["multi"] and v["single"]["snr"] >= MIN_SNR
                          and v["single"]["depth"] > 0]
        if multi_sectors:
            return _vet_multi(tic, searches, multi_sectors, star, with_pixels, result, plot)
        if single_sectors:
            return _vet_single(tic, searches, single_sectors, observed_sectors, star, result, plot)
        best = max(searches.values(), key=lambda v: v["bls"]["snr"])
        result.update(track="none", status="fail", reason=f"NO_DIP_ABOVE_SNR_{MIN_SNR:g}",
                      bls_snr=best["bls"]["snr"])
        return result, plot
    except Exception as exc:
        result.update(status="error", reason=f"{type(exc).__name__}: {exc}",
                      traceback=traceback.format_exc(limit=3))
        return result, plot


def _vet_multi(tic, searches, multi_sectors, star, with_pixels, result, plot):
    best_sector = max(multi_sectors, key=lambda s: searches[s]["bls"]["snr"])
    bls = searches[best_sector]["bls"]
    rp = planet_radius_rj(bls["depth"], star)
    result.update(track="multi", best_sector=best_sector, period=bls["period"], epoch=bls["epoch"],
                  duration_hours=bls["duration"] * 24, depth_ppm=bls["depth"] * 1e6, bls_snr=bls["snr"],
                  bls_snr_without_deepest=bls["rest_snr"], n_full_transits=bls["n_full_transits"],
                  n_transits=bls["n_transits"], rp_rj=rp, multi_sectors=",".join(map(str, multi_sectors)))
    plot.update(best_sector=best_sector, searches=searches)
    if bls["depth"] >= MAX_DEPTH:
        result.update(status="fail", reason=f"DEPTH_ABOVE_{MAX_DEPTH:.0%}")
        return result, plot
    if np.isfinite(rp) and rp > MAX_RADIUS_RJ:
        result.update(status="fail", reason=f"RADIUS_{rp:.2f}_RJ_ABOVE_{MAX_RADIUS_RJ}")
        return result, plot
    sector_results, star_failed = [], False
    for sector in sorted(multi_sectors, key=lambda s: s != best_sector):
        v = searches[sector]
        sector_result = vet_multi_sector(tic, v["lc"], v["bls"], with_pixels and not star_failed)
        star_failed |= sector_result["sector_fail"]
        plot["sectors"][sector] = {"model": sector_result.pop("_model", None),
                                   "flux": sector_result.pop("_flux", None),
                                   "images": sector_result.pop("_images", None)}
        sector_results.append(sector_result)
    result["sector_results"] = sector_results
    failed = [r for r in sector_results if r["sector_fail"]]
    if failed:
        result.update(status="fail", reason="; ".join(f"s{r['sector']}: {r['sector_fail_reasons']}" for r in failed))
    else:
        result.update(status="pass", reason="" if np.isfinite(rp) else "NO_STELLAR_RADIUS")
    best = next(r for r in sector_results if r["sector"] == best_sector)
    for key in ("mod_sig_pri", "mod_sig_sec", "mod_sig_oe", "mod_sig_fa1", "mod_Fred", "mod_secdepth",
                "robovet_disposition", "robovet_reasons", "sweet_fail", "sweet_period_sigma",
                "probability_of_offset", "mean_offset_pixels", "dave_oot_offset_pixels",
                "n_transits_with_centroids", "n_partial_transits_removed"):
        result[key] = best.get(key, np.nan)
    return result, plot


def _vet_single(tic, searches, single_sectors, observed_sectors, star, result, plot):
    best_sector = max(single_sectors, key=lambda s: searches[s]["single"]["snr"])
    ev = searches[best_sector]["single"]
    rp = planet_radius_rj(ev["depth"], star)
    lc = searches[best_sector]["lc"]
    shift = flux_weighted_centroid_shift(lc, ev["epoch"], ev["duration"], ev["depth"])
    coverage = event_coverage(lc["time"], ev["epoch"], ev["duration"])
    result.update(track="single", best_sector=best_sector, epoch=ev["epoch"], duration_hours=ev["duration"] * 24,
                  depth_ppm=ev["depth"] * 1e6, single_snr=ev["snr"], rp_rj=rp,
                  centroid_shift_pixels=shift["shift_pixels"], centroid_shift_probability=shift["shift_probability"],
                  source_offset_pixels=shift["source_offset_pixels"], **coverage,
                  gaia_rv_error=star.get("gaia_rv_error", np.nan))
    plot.update(best_sector=best_sector, searches=searches)


    reasons = []
    if ev["depth"] >= MAX_DEPTH:
        reasons.append(f"DEPTH_ABOVE_{MAX_DEPTH:.0%}")
    if not fully_covered(coverage):
        reasons.append("EVENT_AT_DATA_GAP_OR_EDGE")
    if np.isfinite(rp) and rp > MAX_RADIUS_RJ:
        reasons.append(f"RADIUS_{rp:.2f}_RJ_ABOVE_{MAX_RADIUS_RJ}")
    if (np.isfinite(shift["shift_probability"]) and shift["shift_probability"] > 0.99
            and shift["source_offset_pixels"] > MAX_SOURCE_OFFSET_PIXELS):
        reasons.append(f"SOURCE_OFFSET_{shift['source_offset_pixels']:.1f}_PIXELS")
    rv_error = star.get("gaia_rv_error", np.nan)
    if np.isfinite(rv_error if rv_error is not None else np.nan) and rv_error > MAX_RV_ERROR_KMS:
        reasons.append(f"GAIA_RV_ERROR_{rv_error:.2f}_KMS")
    # Other sectors are only searched for stars that are still candidates.
    if not reasons:
        # Other sectors: more dips of similar depth and duration (Section 6.2, step 4). Every TESS-SPOC
        # sector of the star is checked, including earlier ones at 600 s and 1800 s cadence, and a
        # repeat must pass the same coverage rule as the main dip (ramps at gaps are common).
        try:
            all_sectors = sectors_on_mast(tic)
        except Exception:
            all_sectors = []
        all_sectors = sorted(set(all_sectors) | set(observed_sectors) | set(searches))
        repeats = []
        for sector in all_sectors:
            if sector == best_sector:
                continue
            try:
                other = searches[sector]["lc"] if sector in searches else load_lightcurve(tic, sector)
            except Exception:
                continue
            found = single_event(other["time"], detrend(other["time"], other["flux"], SINGLE_DETREND_WINDOW_DAYS),
                                 other["err"], durations=[ev["duration"]])
            if not (found["snr"] >= MIN_SNR and 0.5 <= found["depth"] / ev["depth"] <= 2):
                continue
            cov = event_coverage(other["time"], found["epoch"], found["duration"])
            if fully_covered(cov):
                repeats.append(f"s{sector}@{found['epoch']:.3f}")
        result["sectors_checked"] = ",".join(map(str, all_sectors))
        result["repeat_events"] = ",".join(repeats)
    result.update(status="fail" if reasons else "pass", reason="---".join(reasons))
    return result, plot


def to_json(result: dict) -> str:
    def clean(v):
        if isinstance(v, (np.floating, float)):
            return None if not np.isfinite(v) else float(v)
        if isinstance(v, (np.integer,)):
            return int(v)
        if isinstance(v, (np.bool_,)):
            return bool(v)
        if isinstance(v, dict):
            return {k: clean(x) for k, x in v.items()}
        if isinstance(v, list):
            return [clean(x) for x in v]
        return v
    return json.dumps(clean(result), indent=1)
