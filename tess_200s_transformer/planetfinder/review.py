"""One-page summary of a vetted candidate for human review (Salinas et al. 2025, Section 6.1, step 4)."""
from __future__ import annotations

from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402

from planetfinder.vetting import trapezoid  # noqa: E402


def _binned(x, y, bins):
    edges = np.linspace(x.min(), x.max(), bins + 1)
    idx = np.digitize(x, edges) - 1
    centres, means = [], []
    for i in range(bins):
        sel = (idx == i) & np.isfinite(y)
        if sel.sum() >= 3:
            centres.append(0.5 * (edges[i] + edges[i + 1]))
            means.append(np.mean(y[sel]))
    return np.array(centres), np.array(means)


def _fold(time, period, epoch):
    return ((time - epoch + 0.5 * period) % period) - 0.5 * period


def _fmt(value, spec=".3g", missing="n/a"):
    try:
        return format(float(value), spec) if np.isfinite(float(value)) else missing
    except (TypeError, ValueError):
        return missing


def _text_panel(ax, result: dict, star: dict):
    lines = [f"TIC {result['tic_id']}   track: {result['track']}   status: {result['status']}",
             f"flagged sectors: {result.get('flagged_sectors', '')}",
             f"Tmag {_fmt(star.get('Tmag'), '.2f')}   Teff {_fmt(star.get('Teff'), '.0f')} K   "
             f"R* {_fmt(star.get('rad'), '.2f')} Rsun   contamination {_fmt(star.get('contratio'), '.3f')}",
             f"Gaia DR3 RV error {_fmt(star.get('gaia_rv_error'), '.2f')} km/s", ""]
    if result["track"] == "multi":
        lines += [f"P = {_fmt(result.get('period'), '.5f')} d   T0 = {_fmt(result.get('epoch'), '.4f')} BTJD",
                  f"duration {_fmt(result.get('duration_hours'), '.2f')} h   depth {_fmt(result.get('depth_ppm'), '.0f')} ppm",
                  f"BLS SNR {_fmt(result.get('bls_snr'), '.1f')}   transits {result.get('n_transits')}",
                  f"Rp = {_fmt(result.get('rp_rj'), '.2f')} RJ", "",
                  "DAVE model-shift (best sector):",
                  f"  primary {_fmt(result.get('mod_sig_pri'), '.1f')} sigma   secondary {_fmt(result.get('mod_sig_sec'), '.1f')}"
                  f"   odd/even {_fmt(result.get('mod_sig_oe'), '.1f')}   threshold {_fmt(result.get('mod_sig_fa1'), '.1f')}",
                  f"  RoboVet: {result.get('robovet_disposition')} {result.get('robovet_reasons') or ''}",
                  f"SWEET at P: {_fmt(result.get('sweet_period_sigma'), '.1f')} sigma"
                  f"{'  (variability flag)' if result.get('sweet_fail') else ''}",
                  f"centroid: offset {_fmt(result.get('mean_offset_pixels'), '.2f')} px from target, "
                  f"probability {_fmt(result.get('probability_of_offset'), '.3f')}, "
                  f"{result.get('n_transits_with_centroids')} transits"]
    else:
        lines += [f"single event at {_fmt(result.get('epoch'), '.4f')} BTJD (sector {result.get('best_sector')})",
                  f"duration {_fmt(result.get('duration_hours'), '.2f')} h   depth {_fmt(result.get('depth_ppm'), '.0f')} ppm"
                  f"   SNR {_fmt(result.get('single_snr'), '.1f')}",
                  f"Rp = {_fmt(result.get('rp_rj'), '.2f')} RJ", "",
                  f"centroid shift {_fmt(result.get('centroid_shift_pixels'), '.4f')} px "
                  f"(probability {_fmt(result.get('centroid_shift_probability'), '.3f')})",
                  f"implied source offset {_fmt(result.get('source_offset_pixels'), '.2f')} px",
                  f"TESS-SPOC sectors searched: {result.get('sectors_checked') or 'n/a'}",
                  f"similar dips in other sectors: {result.get('repeat_events') or 'none'}"]
    if result.get("reason"):
        lines += ["", f"note: {result['reason']}"]
    ax.axis("off")
    ax.text(0, 1, "\n".join(lines), va="top", ha="left", family="monospace", fontsize=8.5,
            transform=ax.transAxes)


def review_page(result: dict, plot: dict, path: Path) -> None:
    star = plot.get("star", {})
    sector = plot.get("best_sector")
    search = plot["searches"][sector]
    lc = search["lc"]
    fig = plt.figure(figsize=(16, 12))
    grid = fig.add_gridspec(3, 3, hspace=0.35, wspace=0.25)

    if result["track"] == "multi":
        sector_plot = plot["sectors"].get(sector, {})
        flux = sector_plot.get("flux")
        flux = search["flux"] if flux is None else flux
        period, epoch = result["period"], result["epoch"]
        duration = result["duration_hours"] / 24
        ax = fig.add_subplot(grid[0, :])
        ax.plot(lc["time"], flux * 1e3, ".", ms=1.5, color="0.3")
        n = np.arange(np.floor((lc["time"].min() - epoch) / period), np.ceil((lc["time"].max() - epoch) / period) + 1)
        for t in epoch + n * period:
            ax.axvline(t, color="tab:red", alpha=0.3, lw=1)
        ax.set(xlabel="BTJD", ylabel="relative flux (ppt)", title=f"TIC {result['tic_id']}  sector {sector}")

        phase = _fold(lc["time"], period, epoch)
        near = np.abs(phase) < 3 * duration
        ax = fig.add_subplot(grid[1, 0])
        ax.plot(phase[near] * 24, flux[near] * 1e3, ".", ms=2, color="0.6")
        x, y = _binned(phase[near] * 24, flux[near] * 1e3, 60)
        ax.plot(x, y, "o", ms=3, color="k")
        model = sector_plot.get("model")
        if model is not None:
            order = np.argsort(phase[near])
            ax.plot(phase[near][order] * 24, model[near][order] * 1e3, color="tab:red", lw=1.5)
        ax.set(xlabel="hours from mid-transit", ylabel="ppt", title="phase-folded transit")

        ax = fig.add_subplot(grid[1, 1])
        number = np.round((lc["time"] - epoch) / period)
        for parity, color, label in ((0, "tab:blue", "even"), (1, "tab:orange", "odd")):
            sel = near & (np.abs(number % 2) == parity)
            if sel.sum() > 5:
                x, y = _binned(phase[sel] * 24, flux[sel] * 1e3, 40)
                ax.plot(x, y, "o-", ms=3, color=color, label=label)
        ax.legend()
        ax.set(xlabel="hours from mid-transit", ylabel="ppt", title="odd vs even transits")

        ax = fig.add_subplot(grid[1, 2])
        secondary = _fold(lc["time"], period, epoch + period / 2)
        near_sec = np.abs(secondary) < 3 * duration
        ax.plot(secondary[near_sec] * 24, flux[near_sec] * 1e3, ".", ms=2, color="0.6")
        x, y = _binned(secondary[near_sec] * 24, flux[near_sec] * 1e3, 40)
        ax.plot(x, y, "o", ms=3, color="k")
        ax.axhline(-result["depth_ppm"] / 1e3 * 0.1, color="tab:red", ls=":", lw=1, label="10% of primary depth")
        ax.legend(fontsize=7)
        ax.set(xlabel="hours from phase 0.5", ylabel="ppt", title="secondary eclipse window")

        ax = fig.add_subplot(grid[2, 0])
        periods, power = search["bls"]["periodogram"]
        ax.plot(periods, power, lw=0.7, color="k")
        ax.axvline(period, color="tab:red", alpha=0.4)
        ax.set(xscale="log", xlabel="period (d)", ylabel="BLS SNR", title="BLS periodogram")

        ax = fig.add_subplot(grid[2, 1])
        images = sector_plot.get("images")
        if images is not None:
            diff = images["diff"]
            vmax = np.nanmax(np.abs(diff))
            ax.imshow(diff, origin="lower", cmap="RdBu_r", vmin=-vmax, vmax=vmax,
                      extent=(0, diff.shape[1], 0, diff.shape[0]))
            ax.plot(*images["diff_fit"], "o", mfc="none", mec="k", ms=12, label="difference centroid")
            ax.plot(*images["before_fit"], "s", mfc="none", mec="0.5", ms=9, label="out-of-transit fit")
            best = next((r for r in result.get("sector_results", []) if r["sector"] == sector), {})
            if best.get("target_col") is not None:
                ax.plot(best["target_col"], best["target_row"], "x", color="k", ms=10, mew=2, label="target")
            ax.legend(fontsize=7, loc="upper right")
            ax.set(title="difference image (out - in transit)", xlabel="column", ylabel="row")
        else:
            ax.axis("off")
            ax.text(0.5, 0.5, "no pixel data", ha="center")
    else:
        ev_epoch, duration = result["epoch"], result["duration_hours"] / 24
        flux = search["flux"]
        ax = fig.add_subplot(grid[0, :])
        ax.plot(lc["time"], flux * 1e3, ".", ms=1.5, color="0.3")
        ax.axvline(ev_epoch, color="tab:red", alpha=0.4)
        ax.set(xlabel="BTJD", ylabel="relative flux (ppt)", title=f"TIC {result['tic_id']}  sector {sector} (single event)")
        near = np.abs(lc["time"] - ev_epoch) < 4 * duration
        ax = fig.add_subplot(grid[1, 0])
        ax.plot((lc["time"][near] - ev_epoch) * 24, flux[near] * 1e3, ".", ms=2, color="0.6")
        x, y = _binned((lc["time"][near] - ev_epoch) * 24, flux[near] * 1e3, 50)
        ax.plot(x, y, "o", ms=3, color="k")
        ax.set(xlabel="hours from event", ylabel="ppt", title="single event")
        for i, axis in enumerate(("col", "row")):
            ax = fig.add_subplot(grid[1, 1 + i])
            values = lc[axis][near]
            ax.plot((lc["time"][near] - ev_epoch) * 24, values - np.nanmedian(values), ".", ms=2, color="0.4")
            ax.axvspan(-duration * 12, duration * 12, color="tab:red", alpha=0.1)
            ax.set(xlabel="hours from event", ylabel="pixels", title=f"flux-weighted centroid ({axis})")
        fig.add_subplot(grid[2, 0]).axis("off")
        fig.add_subplot(grid[2, 1]).axis("off")

    _text_panel(fig.add_subplot(grid[2, 2]), result, star)
    fig.savefig(path, dpi=90, bbox_inches="tight")
    plt.close(fig)
