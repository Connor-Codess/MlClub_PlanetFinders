"""Check candidate stars against catalogs of already-known transiting planets, candidates,
eclipsing binaries and variable stars, so only signals nobody has reported are kept.

Each catalog is checked independently. If one cannot be reached, it is reported as not checked
and the rest still run, so the summary always says exactly which catalogs a candidate list was
cleared against. VizieR and SIMBAD are queried at CDS (Strasbourg) with the Harvard mirrors as
fallback, so an outage at one site does not stop the check.

Matching:
    by TIC ID     ExoFOP community TOIs (CTOIs, which include the Planet Hunters TESS candidates),
                  TESS Ten Thousand EBs (Kostov+ 2025)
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

VIZIER_SERVERS = ("vizier.cds.unistra.fr", "vizier.cfa.harvard.edu")
SIMBAD_SERVERS = ("simbad.cds.unistra.fr", "simbad.harvard.edu")

# VizieR tables downloaded whole and matched by an ID column. Only the tables that list EBs are
# used: J/ApJS/279/50 also has a table of ~900,000 unvetted targets, which must not be matched.
VIZIER_ID_CATALOGS = {
    "tess_10k_eb": (("J/ApJS/279/50/table3", "J/ApJS/279/50/table4"), "TIC",
                    "TESS Ten Thousand EBs (Kostov+ 2025)"),
    "kepler_eb": (("J/AJ/151/68/catalog",), "KIC", "Kepler EB catalog (Kirk+ 2016)"),
}
# VizieR tables matched by sky position: (table, variability-type column or None).
POSITION_CATALOGS = {
    "gaia_dr3_eb": (("I/358/veb", None), "Gaia DR3 eclipsing binaries"),
    "vsx": (("B/vsx/vsx", "Type"), "AAVSO VSX variable stars"),
    "asassn_variable": (("II/366/catv2021", "Type"), "ASAS-SN variable stars"),
}
# Variable-star types (VSX / ASAS-SN / GCVS notation) that would explain a transit-like dip:
# eclipsing, ellipsoidal, and VSX's "EP" (transiting exoplanet).
ECLIPSING_TYPES = {"E", "EA", "EB", "EW", "EP", "ELL", "ED", "ESD", "EC", "EB/KE", "EW/KW"}
# SIMBAD object types that would explain the signal: eclipsing or ellipsoidal binaries,
# spectroscopic binaries, planets and planet candidates.
SIMBAD_EXPLAINING_TYPES = {"EB*", "EB?", "El*", "El?", "SB*", "SB?", "Pl", "Pl?"}
# Any variable-star type, used only with exclude_all_variables=True.
SIMBAD_VARIABLE_TYPES = SIMBAD_EXPLAINING_TYPES | {
    "V*", "V*?", "Pu*", "RR*", "Ce*", "dS*", "gD*", "SX*", "LP*", "Mi*", "sr*", "Ro*", "BY*", "RS*",
    "Er*", "Fl*", "Ir*", "Or*", "TT*", "Ae*", "Em*", "WU*", "BS*", "EB", "**"}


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


_working_server: dict = {}


def _with_mirrors(service: str, servers: tuple, query, attempts: int = 2):
    """Run query(server) on the first server that answers, remembering it for later calls.

    Each server is tried `attempts` times, since the mirrors occasionally time out.
    """
    order = sorted(servers, key=lambda name: name != _working_server.get(service))
    errors = []
    for server in order:
        for _ in range(attempts):
            try:
                result = query(server)
                _working_server[service] = server
                return result
            except Exception as exc:
                errors.append(f"{server}: {type(exc).__name__}: {str(exc)[:120]}")
                if "404" in str(exc):
                    break
    raise RuntimeError("; ".join(errors[-2:]))


def _vizier(server: str, **kwargs):
    from astroquery.vizier import Vizier
    vizier = Vizier(**kwargs)
    vizier.VIZIER_SERVER = server
    return vizier


def _vizier_ids(tables: tuple, id_column: str) -> set[int]:
    ids = set()
    for table_name in tables:
        tables_found = _with_mirrors("vizier", VIZIER_SERVERS, lambda server: _vizier(
            server, row_limit=-1, columns=[id_column]).get_catalogs(table_name))
        if table_name not in tables_found.keys():
            raise RuntimeError(f"{table_name} not found")
        values = pd.to_numeric(pd.Series(np.asarray(tables_found[table_name][id_column]).astype(str)),
                               errors="coerce")
        ids |= set(values.dropna().astype("int64").tolist())
    return ids


def _cone_matches(positions: pd.DataFrame, table_name: str, type_column, radius_arcsec: float,
                  batch: int = 500) -> pd.DataFrame:
    """Every catalog source within radius_arcsec of each star: tic_id, sep_arcsec and the type."""
    from astropy import units as u
    from astropy.coordinates import SkyCoord
    stars = positions.dropna(subset=["ra", "dec"]).reset_index(drop=True)
    columns = ["_RAJ2000", "_DEJ2000"] + ([type_column] if type_column else [])
    rows = []
    for start in range(0, len(stars), batch):
        chunk = stars.iloc[start:start + batch].reset_index(drop=True)
        coords = SkyCoord(chunk.ra.to_numpy(), chunk.dec.to_numpy(), unit="deg")
        result = _with_mirrors("vizier", VIZIER_SERVERS, lambda server: _vizier(
            server, row_limit=-1, columns=columns).query_region(coords, radius=radius_arcsec * u.arcsec,
                                                                catalog=table_name))
        if table_name not in result.keys():
            continue
        found = result[table_name]
        index = np.asarray(found["_q"], dtype=int) - 1          # _q is the 1-based input row
        source = SkyCoord(np.asarray(found["_RAJ2000"], dtype=float),
                          np.asarray(found["_DEJ2000"], dtype=float), unit="deg")
        frame = pd.DataFrame({"tic_id": chunk.tic_id.to_numpy()[index],
                              "sep_arcsec": coords[index].separation(source).arcsec})
        frame["type"] = (pd.Series(np.asarray(found[type_column]).astype(str)).str.strip().to_numpy()
                         if type_column else "")
        rows.append(frame)
    return pd.concat(rows, ignore_index=True) if rows else pd.DataFrame(columns=["tic_id", "sep_arcsec", "type"])


def _simbad_matches(positions: pd.DataFrame, radius_arcsec: float, batch: int = 2000) -> pd.DataFrame:
    """SIMBAD objects within radius_arcsec: one row per (star, object, any of its object types)."""
    from astropy.table import Table
    from astroquery.simbad import SimbadClass
    query = f"""SELECT c.tic_id, b.main_id, b.otype AS main_type, o.otype AS any_type,
        DISTANCE(POINT('ICRS', c.ra, c.dec), POINT('ICRS', b.ra, b.dec)) * 3600 AS sep_arcsec
        FROM TAP_UPLOAD.cands AS c
        JOIN basic AS b ON 1 = CONTAINS(POINT('ICRS', b.ra, b.dec),
                                         CIRCLE('ICRS', c.ra, c.dec, {radius_arcsec / 3600.0}))
        LEFT JOIN otypes AS o ON o.oidref = b.oid"""

    def run(server: str, upload: Table):
        simbad = SimbadClass()
        simbad.server = server
        return simbad.query_tap(query, cands=upload, maxrec=2_000_000, async_job=True).to_pandas()

    stars = positions.dropna(subset=["ra", "dec"])[["tic_id", "ra", "dec"]]
    frames = []
    for start in range(0, len(stars), batch):
        upload = Table.from_pandas(stars.iloc[start:start + batch].reset_index(drop=True))
        frames.append(_with_mirrors("simbad", SIMBAD_SERVERS, lambda server: run(server, upload)))
    return pd.concat(frames, ignore_index=True)


def is_eclipsing_type(value) -> bool:
    """True for variable types like EA, EW, EA/RS, EB:, ELL or EP."""
    if not isinstance(value, str) or not value.strip():
        return False
    tokens = [t.strip().rstrip(":").upper() for t in value.replace("+", "/").replace("|", "/").split("/")]
    return any(t in ECLIPSING_TYPES for t in tokens)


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

    for name, (tables, id_column, _) in VIZIER_ID_CATALOGS.items():
        try:
            ids = _vizier_ids(tables, id_column)
            if id_column == "KIC":
                mark(name, set(kic.tic_id[kic.kic.astype("int64").isin(list(ids))]) if len(kic) else set())
            else:
                mark(name, ids)
        except Exception as exc:
            out.failed[name] = f"{type(exc).__name__}: {exc}"

    have_positions = out.table.ra.notna().any()
    for name, ((table_name, type_column), _) in POSITION_CATALOGS.items():
        if not have_positions:
            out.failed[name] = "no positions"
            continue
        try:
            matches = _cone_matches(out.table, table_name, type_column, neighbor_arcsec)
            matches["eclipsing"] = True if type_column is None else matches.type.map(is_eclipsing_type)
            same = matches[matches.sep_arcsec <= same_star_arcsec].sort_values("sep_arcsec")
            if type_column:
                out.table[f"{name}_type"] = out.table.tic_id.map(
                    same.drop_duplicates("tic_id").set_index("tic_id").type)
            excluded = same if exclude_all_variables else same[same.eclipsing.astype(bool)]
            mark(name, set(excluded.tic_id))
            neighbors = matches[(matches.sep_arcsec > same_star_arcsec) & matches.eclipsing.astype(bool)]
            out.table[f"near_{name}"] = out.table.tic_id.isin(neighbors.tic_id)
        except Exception as exc:
            out.failed[name] = f"{type(exc).__name__}: {exc}"

    if have_positions:
        try:
            matches = _simbad_matches(out.table, same_star_arcsec).sort_values("sep_arcsec")
            types = matches.groupby("tic_id").agg(
                main_type=("main_type", "first"),
                any_types=("any_type", lambda t: {str(x).strip() for x in t if pd.notna(x)}))
            excluding = SIMBAD_VARIABLE_TYPES if exclude_all_variables else SIMBAD_EXPLAINING_TYPES
            types["excluded"] = types.any_types.apply(lambda t: bool(excluding & t))
            out.table["simbad_type"] = out.table.tic_id.map(types.main_type)
            mark("simbad", set(types.index[types.excluded]))
        except Exception as exc:
            out.failed["simbad"] = f"{type(exc).__name__}: {exc}"

    flags = [c for c in out.table.columns if c.startswith("in_")]
    out.table["known_elsewhere"] = out.table[flags].any(axis=1) if flags else False
    out.table["matched_catalogs"] = out.table[flags].apply(
        lambda r: ",".join(c[3:] for c in flags if r[c]), axis=1) if flags else ""
    near = [c for c in out.table.columns if c.startswith("near_")]
    out.table["near_known_variable"] = out.table[near].any(axis=1) if near else False
    return out
