"""DAVE's model-shift test (Coughlin) and RoboVet decision rules."""
from __future__ import annotations

import os
import shutil
import subprocess
import tempfile
from pathlib import Path

import numpy as np

SOURCE = Path(__file__).with_name("modshift.cpp")
OUTPUT_KEYS = ("mod_sig_pri", "mod_sig_sec", "mod_sig_ter", "mod_sig_pos", "mod_sig_oe", "mod_dmm",
               "mod_shape", "mod_sig_fa1", "mod_sig_fa2", "mod_Fred", "mod_ph_pri", "mod_ph_sec",
               "mod_ph_ter", "mod_ph_pos", "mod_secdepth", "mod_secdeptherr")


def binary_path() -> Path:
    """Compile modshift.cpp once per machine and return the executable's path."""
    cache = Path(os.environ.get("PLANETFINDER_CACHE", Path.home() / ".cache" / "planetfinder"))
    binary = cache / "modshift"
    if binary.exists() and binary.stat().st_mtime >= SOURCE.stat().st_mtime:
        return binary
    if shutil.which("g++") is None:
        raise RuntimeError("g++ is needed to compile the model-shift test")
    cache.mkdir(parents=True, exist_ok=True)
    partial = cache / f"modshift.{os.getpid()}"
    subprocess.run(["g++", "-std=c++11", "-Wno-unused-result", "-O3", "-o", str(partial), str(SOURCE)],
                   check=True, capture_output=True)
    partial.replace(binary)
    return binary


def run_modshift(time: np.ndarray, flux: np.ndarray, model: np.ndarray, period: float, epoch: float,
                 timeout: float = 120.0) -> dict:
    """Run the model-shift test.

    flux and model are fractional, with an out-of-transit level of zero and the transit negative,
    as DAVE passes them. Returns the 16 values listed in OUTPUT_KEYS.
    """
    keep = np.isfinite(time) & np.isfinite(flux) & np.isfinite(model)
    with tempfile.TemporaryDirectory(prefix="modshift-") as work:
        data = Path(work) / "input.dat"
        np.savetxt(data, np.c_[time[keep], flux[keep], model[keep]])
        result = subprocess.run([str(binary_path()), str(data), str(Path(work) / "out"), "target",
                                 repr(float(period)), repr(float(epoch)), "0"],
                                capture_output=True, text=True, timeout=timeout, cwd=work)
    fields = result.stdout.split()
    if result.returncode != 0 or len(fields) < len(OUTPUT_KEYS) + 1:
        raise RuntimeError(f"modshift failed (exit {result.returncode}): {result.stderr.strip()[:200]}")
    return {key: float(value) for key, value in zip(OUTPUT_KEYS, fields[1:])}


def robovet(ms: dict) -> dict:
    """DAVE's RoboVet rules (vetting/RoboVet.py), unchanged."""
    reasons = []
    not_transit_like = False
    if ms["mod_sig_pri"] / ms["mod_Fred"] < ms["mod_sig_fa1"] and ms["mod_sig_pri"] > 0:
        reasons.append("SIG_PRI_OVER_FRED_TOO_LOW")
        not_transit_like = True
    if (ms["mod_sig_pri"] - ms["mod_sig_ter"] < ms["mod_sig_fa2"] and ms["mod_sig_pri"] > 0
            and ms["mod_sig_ter"] > 0):
        reasons.append("SIG_PRI_MINUS_SIG_TER_TOO_LOW")
        not_transit_like = True
    if (ms["mod_sig_pri"] - ms["mod_sig_pos"] < ms["mod_sig_fa2"] and ms["mod_sig_pri"] > 0
            and ms["mod_sig_pos"] > 0):
        reasons.append("SIG_PRI_MINUS_SIG_POS_TOO_LOW")
        not_transit_like = True
    if ms["mod_dmm"] > 1.5:
        reasons.append("INDIV_DEPTHS_NOT_CONSISTENT")
        not_transit_like = True
    if ms["mod_shape"] > 0.3:
        reasons.append("SINUSOIDAL_VIA_MODSHIFT")
        not_transit_like = True

    significant_secondary = False
    if (ms["mod_sig_sec"] / ms["mod_Fred"] > ms["mod_sig_fa1"] and ms["mod_sig_sec"] > 0
            and (ms["mod_sig_sec"] - ms["mod_sig_ter"] > ms["mod_sig_fa2"] or ms["mod_sig_ter"] > 0)
            and (ms["mod_sig_sec"] - ms["mod_sig_pri"] > ms["mod_sig_fa2"] or ms["mod_sig_pri"] > 0)):
        reasons.append("SIG_SEC_IN_MODEL_SHIFT")
        significant_secondary = True
    if ms["mod_sig_oe"] > ms["mod_sig_fa1"]:
        reasons.append("ODD_EVEN_DIFF")
        significant_secondary = True

    false_positive = not_transit_like or significant_secondary
    return {"disposition": "false positive" if false_positive else "candidate",
            "not_transit_like": not_transit_like, "significant_secondary": significant_secondary,
            "reasons": "---".join(reasons)}
