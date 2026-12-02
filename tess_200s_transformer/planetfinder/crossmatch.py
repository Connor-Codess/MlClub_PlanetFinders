"""Check candidate stars against catalogs of already-known transiting planets, candidates,
eclipsing binaries and variable stars, so only signals nobody has reported are kept.

Each catalog is checked independently. If one cannot be reached, it is reported as not checked
and the rest still run, so the summary always says exactly which catalogs a candidate list was
cleared against.

Matching:
    by TIC ID     ExoFOP community TOIs (CTOIs); catalogs on VizieR that list TIC IDs
    by KIC ID     Kepler Objects of Interest (any disposition) and the Kepler EB catalog
    by position   Gaia DR3 eclipsing binaries, AAVSO VSX, ASAS-SN variables, SIMBAD. A match within
                  `same_star_arcsec` counts as the same star. A known eclipsing binary within
                  `neighbor_arcsec` (about two TESS pixels) is recorded as a possible blend but kept.

Variable-star catalogs also list rotating (spotted) and pulsating stars, and planets do orbit such
stars, so by default a star is excluded only if a catalog lists it as eclipsing, ellipsoidal, a
spectroscopic binary or a transiting planet; any other variability type is recorded in a column
but kept. Pass exclude_all_variables=True to exclude every variable-star match.
"""
from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np
import pandas as pd

CTOI_URL = "https://exofop.ipac.caltech.edu/tess/download_ctoi.php?sort=ctoi&output=csv"
KOI_URL = ("https://exoplanetarchive.ipac.caltech.edu/TAP/sync?query="
           "select+kepid,kepoi_name,koi_disposition+from+cumulative&format=csv")

# VizieR catalogs downloaded whole and matched by an ID column.
VIZIER_ID_CATALOGS = {
    "tess_10k_eb": ("J/ApJS/279/50", "TIC", "TESS Ten Thousand EBs (Kostov+ 2025)"),
    "kepler_eb": ("J/AJ/151/68", "KIC", "Kepler EB catalog (Kirk+ 2016)"),
    "planet_hunters_tess": ("J/MNRAS/501/4669", "TIC", "Planet Hunters TESS candidates (Eisner+ 2021)"),
}
# VizieR catalogs matched by sky position through the CDS XMatch service.
POSITION_CATALOGS = {
    "gaia_dr3_eb": ("vizier:I/358/veb", "Gaia DR3 eclipsing binaries"),
    "vsx": ("vizier:B/vsx/vsx", "AAVSO VSX variable stars"),
    "asassn_variable": ("vizier:II/366/catalog", "ASAS-SN variable stars"),
}
# Variable-star types (VSX / ASAS-SN / GCVS notation) that would explain a transit-like dip:
# eclipsing, ellipsoidal, and VSX's "EP" (transiting exoplanet).
ECLIPSING_TYPES = {"E", "EA", "EB", "EW", "EP", "ELL", "ED", "ESD", "EC", "EB/KE", "EW/KW"}
# SIMBAD object types that would explain the signal: eclipsing or ellipsoidal binaries,
# spectroscopic binaries, planets and planet candidates.
SIMBAD_EXPLAINING_TYPES = {"EB*", "EB?", "El*", "El?", "SB*", "SB?", "Pl", "Pl?"}


@dataclass
class CrossmatchResult:
    table: pd.DataFrame                                  # one row per TIC, a column per catalog
    checked: dict = field(default_factory=dict)          # catalog -> number of matches
    failed: dict = field(default_factory=dict)           # catalog -> reason it was not checked


def tic_positions(tics: list[int], batch: int = 500) -> pd.DataFrame:
    """RA, Dec (J2000) and KIC ID for each TIC ID, from the TIC at MAST."""
    from astroquery.mast import Catalogs
    frames = []
    for start in range(0, len(tics), batch):
        t = Catalogs.query_criteria(catalog="Tic", ID=[int(x) for x in tics[start:start + batch]])
        frames.append(pd.DataFrame({"tic_id": np.asarray(t["ID"]).astype("int64"),
                                    "ra": np.asarray(t["ra"], dtype=float),
                                    "dec": np.asarray(t["dec"], dtype=float),
                                    "kic": pd.to_numeric(pd.Series(np.asarray(t["KIC"]).astype(str)),
                                                         errors="coerce").to_numpy()}))
    positions = pd.concat(frames, ignore_index=True).drop_duplicates("tic_id")
    positions.loc[~(positions.kic > 0), "kic"] = np.nan   # the TIC uses -999 or blank for "no KIC"
    return positions


def _vizier_ids(catalog: str, id_column: str) -> set[int]:
    from astroquery.vizier import Vizier
    tables = Vizier(row_limit=-1, columns=["**"]).get_catalogs(catalog)
    # Use the largest table that has the ID column: the main catalog, not small auxiliary tables.
    candidates = [(len(t), t, name) for t in tables for name in t.colnames
                  if name.upper() == id_column.upper() or name.upper().startswith(id_column.upper())]
    if not candidates:
        raise RuntimeError(f"no {id_column} column found in {catalog}")
    _, table, name = max(candidates, key=lambda c: c[0])
    values = pd.to_numeric(pd.Series(np.asarray(table[name]).astype(str)), errors="coerce")
    return set(values.dropna().astype("int64").tolist())


def is_eclipsing_type(value) -> bool:
    """True for variable types like EA, EW, EA/RS, EB:, ELL or EP."""
    if not isinstance(value, str) or not value.strip():
        return False
    tokens = [t.strip().rstrip(":").upper() for t in value.replace("+", "/").replace("|", "/").split("/")]
    return any(t in ECLIPSING_TYPES for t in tokens)


def _type_column(frame: pd.DataFrame):
    names = [c for c in frame.columns if c.lower() in ("type", "vartype", "var_type", "main_type")]
    names = names or [c for c in frame.columns if "type" in c.lower()]
    return names[0] if names else None


def _xmatch(positions: pd.DataFrame, catalog: str, radius_arcsec: float) -> pd.DataFrame:
    from astropy import units as u
    from astropy.table import Table
    from astroquery.xmatch import XMatch
    upload = Table.from_pandas(positions[["tic_id", "ra", "dec"]].dropna())
    result = XMatch.query(cat1=upload, cat2=catalog, max_distance=radius_arcsec * u.arcsec,
                          colRA1="ra", colDec1="dec")
    return result.to_pandas()


def crossmatch(tics: list[int], same_star_arcsec: float = 5.0, neighbor_arcsec: float = 42.0,
               exclude_all_variables: bool = False, log=print) -> CrossmatchResult:
    out = CrossmatchResult(table=pd.DataFrame({"tic_id": np.asarray(sorted(set(tics)), dtype="int64")}))
    if not len(out.table):
        return out

    try:
        positions = tic_positions(out.table.tic_id.tolist())
        out.table = out.table.merge(positions, on="tic_id", how="left")
    except Exception as exc:
        out.failed["positions"] = f"{type(exc).__name__}: {exc}"
        out.table["ra"] = out.table["dec"] = out.table["kic"] = np.nan
        log(f"  Could not get TIC positions, so position-based catalogs are skipped ({exc})")

    def mark(name: str, matched: set) -> None:
        out.table[f"in_{name}"] = out.table.tic_id.isin(list(matched))
        out.checked[name] = int(out.table[f"in_{name}"].sum())

    try:
        ctoi = pd.read_csv(CTOI_URL, usecols=["TIC ID"])
        mark("ctoi", set(ctoi["TIC ID"].astype("int64")))
    except Exception as exc:
        out.failed["ctoi"] = str(exc)

    kic = out.table.dropna(subset=["kic"])
    if len(kic):
        try:
            koi = pd.read_csv(KOI_URL)
            kepids = set(koi.kepid.astype("int64"))
            mark("kepler_koi", set(kic.tic_id[kic.kic.astype("int64").isin(list(kepids))]))
        except Exception as exc:
            out.failed["kepler_koi"] = str(exc)
    else:
        out.table["in_kepler_koi"] = False
        out.checked["kepler_koi"] = 0

    for name, (catalog, id_column, _) in VIZIER_ID_CATALOGS.items():
        try:
            ids = _vizier_ids(catalog, id_column)
            if id_column == "KIC":
                mark(name, set(kic.tic_id[kic.kic.astype("int64").isin(list(ids))]) if len(kic) else set())
            else:
                mark(name, ids)
        except Exception as exc:
            out.failed[name] = f"{type(exc).__name__}: {exc}"

    have_positions = out.table.ra.notna().any()
    for name, (catalog, _) in POSITION_CATALOGS.items():
        if not have_positions:
            out.failed[name] = "no positions"
            continue
        try:
            matches = _xmatch(out.table, catalog, neighbor_arcsec)
            type_col = _type_column(matches)
            if name == "gaia_dr3_eb":
                matches["eclipsing"] = True
            elif type_col:
                matches["eclipsing"] = matches[type_col].map(is_eclipsing_type)
            else:
                raise RuntimeError("no variability-type column in the result")
            same = matches[matches.angDist <= same_star_arcsec].sort_values("angDist")
            if type_col:
                out.table[f"{name}_type"] = out.table.tic_id.map(same.drop_duplicates("tic_id")
                                                                 .set_index("tic_id")[type_col])
            excluded = same if exclude_all_variables else same[same.eclipsing]
            mark(name, set(excluded.tic_id))
            neighbors = matches[(matches.angDist > same_star_arcsec) & matches.eclipsing]
            out.table[f"near_{name}"] = out.table.tic_id.isin(neighbors.tic_id)
        except Exception as exc:
            out.failed[name] = f"{type(exc).__name__}: {exc}"

    if have_positions:
        try:
            matches = _xmatch(out.table, "simbad", same_star_arcsec)
            type_columns = [c for c in matches.columns if "type" in c.lower()]
            if not type_columns:
                raise RuntimeError("no object-type column in the SIMBAD result")
            matches = matches.sort_values("angDist")
            types = matches[type_columns].astype(str).agg("|".join, axis=1)
            explains = types.apply(lambda s: bool(SIMBAD_EXPLAINING_TYPES & {t.strip() for t in s.split("|")}))
            main_col = _type_column(matches) or type_columns[0]
            out.table["simbad_type"] = out.table.tic_id.map(matches.drop_duplicates("tic_id")
                                                             .set_index("tic_id")[main_col])
            mark("simbad", set(matches.tic_id if exclude_all_variables else matches.tic_id[explains]))
        except Exception as exc:
            out.failed["simbad"] = f"{type(exc).__name__}: {exc}"

    flags = [c for c in out.table.columns if c.startswith("in_")]
    out.table["known_elsewhere"] = out.table[flags].any(axis=1) if flags else False
    out.table["matched_catalogs"] = out.table[flags].apply(
        lambda r: ",".join(c[3:] for c in flags if r[c]), axis=1) if flags else ""
    near = [c for c in out.table.columns if c.startswith("near_")]
    out.table["near_known_variable"] = out.table[near].any(axis=1) if near else False
    return out
