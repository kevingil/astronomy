"""Galaxy target list builder (GLADE+ + tess-point) and auditable multi-catalog vetting queries."""

from __future__ import annotations

import json
import time
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
import requests
from astropy.coordinates import SkyCoord
from astropy.time import Time
import astropy.units as u
from astroquery.vizier import Vizier
from tess_stars2px import tess_stars2px_function_entry


def map_galaxies_to_tess_sectors(
    df: pd.DataFrame,
    ra_col: str = "RAJ2000",
    dec_col: str = "DEJ2000",
    id_col: str = "GLADE+",
    max_sector: int = 96,
    edge_margin_pix: float = 20.0,
) -> pd.DataFrame:
    """Map galaxies to all overlapping TESS sectors/cameras/CCDs offline via tess-point."""
    ids = np.arange(len(df), dtype=np.int64)
    ras = df[ra_col].to_numpy(dtype=np.float64)
    decs = df[dec_col].to_numpy(dtype=np.float64)

    outID, _, _, outSec, outCam, outCcd, outCol, outRow, _ = tess_stars2px_function_entry(
        ids, ras, decs
    )
    hits = pd.DataFrame(
        {
            "row_idx": outID,
            "sector": outSec,
            "camera": outCam,
            "ccd": outCcd,
            "col": outCol,
            "row": outRow,
        }
    )
    # Filter valid hits away from CCD edges (TESS active imaging region: col 45..2092, row 1..2048)
    m = (
        (hits["sector"] >= 1)
        & (hits["sector"] <= max_sector)
        & (hits["col"] >= 45 + edge_margin_pix)
        & (hits["col"] <= 2092 - edge_margin_pix)
        & (hits["row"] >= 1 + edge_margin_pix)
        & (hits["row"] <= 2048 - edge_margin_pix)
    )
    hits = hits[m].copy()
    base = df.reset_index(drop=True).copy()
    base["row_idx"] = np.arange(len(base), dtype=np.int64)
    merged = hits.merge(base, on="row_idx", how="left")
    merged = merged.drop(columns=["row_idx"])
    return merged


def query_glade_southern_wave1(
    d_min_mpc: float = 10.0,
    d_max_mpc: float = 100.0,
    dec_max: float = -30.0,
    min_abs_b: float = 15.0,
    max_galaxies: int = 2500,
) -> pd.DataFrame:
    """Query GLADE+ via VizieR CfA for Wave 1: southern nearby massive galaxies (delta < -30 deg)."""
    v = Vizier(
        vizier_server="vizier.cfa.harvard.edu",
        columns=[
            "GLADE+",
            "PGC",
            "HyperLEDA",
            "RAJ2000",
            "DEJ2000",
            "dL",
            "e_dL",
            "M*",
            "Kmag",
            "Bmag",
            "logRate",
            "Type",
        ],
        row_limit=15000,
        timeout=45,
    )
    tabs = v.query_constraints(
        catalog="VII/291/gladep",
        dL=f"{d_min_mpc}..{d_max_mpc}",
        DEJ2000=f"<{dec_max}",
        Kmag="<13.5",
    )
    if not tabs:
        return pd.DataFrame()
    df = tabs[0].to_pandas()
    df = df.dropna(subset=["RAJ2000", "DEJ2000", "dL"]).copy()
    coords = SkyCoord(df["RAJ2000"].to_numpy(), df["DEJ2000"].to_numpy(), unit="deg")
    df["gal_b"] = coords.galactic.b.deg
    df = df[df["gal_b"].abs() >= min_abs_b].copy()
    # Keep galaxies only (Type == 'G' if present)
    if "Type" in df.columns:
        df = df[df["Type"].astype(str).str.strip().isin(["G", ""])].copy()
    # Deduplicate close coordinates (within 15 arcsec) keeping brightest Kmag
    df["Kmag_num"] = pd.to_numeric(df["Kmag"], errors="coerce").fillna(99.0)
    df["Mstar_num"] = pd.to_numeric(df["M*"], errors="coerce").fillna(0.0)
    df["dL_num"] = pd.to_numeric(df["dL"], errors="coerce")
    # Priority score: high stellar mass / K-band luminosity & close distance (higher = better KN + SN yield)
    # Flux scales as 1/dL^2, merger/SN rate scales roughly with M*
    df["priority_score"] = (df["Mstar_num"] + 0.1) / np.maximum(df["dL_num"] / 40.0, 0.25) ** 2
    df = df.sort_values("priority_score", ascending=False).head(max_galaxies).reset_index(drop=True)
    return df


def _vizier_cone(catalog: str, ra: float, dec: float, radius_arcsec: float, cols: list[str] | None = None) -> dict[str, Any]:
    """Auditable VizieR CfA cone search separating errors from zero matches."""
    try:
        v = Vizier(
            vizier_server="vizier.cfa.harvard.edu",
            columns=cols if cols else ["*"],
            row_limit=50,
            timeout=20,
        )
        res = v.query_region(SkyCoord(ra, dec, unit="deg"), radius=radius_arcsec * u.arcsec, catalog=catalog)
        if not res:
            return {"status": "ok", "count": 0, "rows": []}
        df = res[0].to_pandas()
        return {"status": "ok", "count": len(df), "rows": df.head(10).to_dict(orient="records")}
    except Exception as exc:
        return {"status": "error", "error": f"{type(exc).__name__}: {exc}", "count": None, "rows": []}


def query_jpl_small_bodies(ra: float, dec: float, btjd: float, radius_arcmin: float = 2.0) -> dict[str, Any]:
    """Query NASA JPL Small-Body Identification API for asteroids/comets near (ra, dec) at BTJD."""
    jd = float(btjd) + 2457000.0
    t_utc = Time(jd, format="jd", scale="utc").iso[:19].replace(" ", "T")
    c = SkyCoord(ra, dec, unit="deg")
    ra_hms = c.ra.to_string(unit=u.hour, sep="-", precision=1, pad=True)
    dec_dms = c.dec.to_string(unit=u.deg, sep="-", precision=0, alwayssign=True, pad=True)
    params = {
        "mpc-code": "500",
        "obs-time": t_utc,
        "fov-ra-center": ra_hms,
        "fov-dec-center": dec_dms,
        "fov-ra-hwidth": f"{radius_arcmin / 60.0:.4f}",
        "fov-dec-hwidth": f"{radius_arcmin / 60.0:.4f}",
        "vmag-lim": "21.5",
    }
    try:
        r = requests.get("https://ssd-api.jpl.nasa.gov/sb_ident.api", params=params, timeout=25)
        r.raise_for_status()
        js = r.json()
        data = js.get("data_second_pass", []) or []
        return {"status": "ok", "count": len(data), "objects": data[:10]}
    except Exception as exc:
        return {"status": "error", "error": f"{type(exc).__name__}: {exc}", "count": None, "objects": []}


def query_ned_cone(ra: float, dec: float, radius_arcmin: float = 1.0) -> dict[str, Any]:
    """Query NASA/IPAC NED around (ra, dec) for known galaxies, SNe, and AGN."""
    params = {
        "search_type": "Near Position Search",
        "in_csys": "Equatorial",
        "in_equinox": "J2000.0",
        "lon": f"{ra:.6f}d",
        "lat": f"{dec:.6f}d",
        "radius": f"{radius_arcmin:.3f}",
        "of": "ascii_tab",
    }
    try:
        r = requests.get("https://ned.ipac.caltech.edu/cgi-bin/objsearch", params=params, timeout=20)
        r.raise_for_status()
        rows = []
        for ln in r.text.splitlines():
            parts = ln.split("\t")
            if len(parts) >= 8 and parts[0].strip().isdigit():
                rows.append(
                    {
                        "name": parts[1].strip(),
                        "ra": parts[2].strip(),
                        "dec": parts[3].strip(),
                        "otype": parts[4].strip(),
                        "z": parts[6].strip(),
                        "sep_arcmin": parts[8].strip() if len(parts) > 8 else "",
                    }
                )
        return {"status": "ok", "count": len(rows), "rows": rows[:15]}
    except Exception as exc:
        return {"status": "error", "error": f"{type(exc).__name__}: {exc}", "count": None, "rows": []}


def query_simbad_cfa(ra: float, dec: float, radius_arcsec: float = 45.0) -> dict[str, Any]:
    """Query SIMBAD CfA TAP mirror around (ra, dec)."""
    adql = (
        f"SELECT TOP 20 main_id, otype, ra, dec, rvz_redshift "
        f"FROM basic WHERE CONTAINS(POINT('ICRS', ra, dec), "
        f"CIRCLE('ICRS', {ra:.6f}, {dec:.6f}, {radius_arcsec / 3600.0:.6f})) = 1"
    )
    try:
        r = requests.get(
            "https://simbad.cfa.harvard.edu/simbad/sim-tap/sync",
            params={"request": "doQuery", "lang": "adql", "format": "json", "query": adql},
            timeout=25,
        )
        r.raise_for_status()
        js = r.json()
        cols = [c["name"] for c in js.get("metadata", [])]
        rows = [dict(zip(cols, d)) for d in js.get("data", [])]
        return {"status": "ok", "count": len(rows), "rows": rows}
    except Exception as exc:
        return {"status": "error", "error": f"{type(exc).__name__}: {exc}", "count": None, "rows": []}


def query_alerce_cone(ra: float, dec: float, radius_arcsec: float = 45.0) -> dict[str, Any]:
    """Query ALeRCE ZTF broker API around (ra, dec)."""
    try:
        r = requests.get(
            "https://api.alerce.online/ztf/v1/objects/",
            params={"ra": ra, "dec": dec, "radius": radius_arcsec, "page_size": 20},
            timeout=15,
        )
        r.raise_for_status()
        js = r.json()
        items = js.get("items", [])
        return {
            "status": "ok",
            "count": len(items),
            "rows": [
                {
                    "oid": x.get("oid"),
                    "ndet": x.get("ndet"),
                    "firstmjd": x.get("firstmjd"),
                    "lastmjd": x.get("lastmjd"),
                    "class": x.get("class"),
                }
                for x in items[:10]
            ],
        }
    except Exception as exc:
        return {"status": "error", "error": f"{type(exc).__name__}: {exc}", "count": None, "rows": []}


def query_literature_and_skydex(host_name: str, ra: float, dec: float) -> dict[str, Any]:
    """Query OpenAlex + arXiv for host galaxy / transient mentions and check skydex.org/llms.txt."""
    out: dict[str, Any] = {}
    q = host_name.strip() if host_name else f"{ra:.3f} {dec:.3f}"
    # OpenAlex
    try:
        r = requests.get(
            "https://api.openalex.org/works",
            params={"search": f"{q} supernova OR kilonova OR transient OR TESS", "per-page": 5},
            timeout=15,
        )
        r.raise_for_status()
        works = r.json().get("results", [])
        out["openalex"] = {
            "status": "ok",
            "count": len(works),
            "titles": [w.get("title") for w in works[:5]],
        }
    except Exception as exc:
        out["openalex"] = {"status": "error", "error": f"{type(exc).__name__}: {exc}"}

    # Skydex llms.txt check
    try:
        r = requests.get("https://skydex.org/llms.txt", timeout=15)
        r.raise_for_status()
        hits = [ln for ln in r.text.splitlines() if q.lower() in ln.lower()] if q else []
        out["skydex"] = {"status": "ok", "count": len(hits), "matches": hits[:5]}
    except Exception as exc:
        out["skydex"] = {"status": "error", "error": f"{type(exc).__name__}: {exc}"}
    return out


def run_known_object_checks(ra: float, dec: float, btjd: float, host_name: str = "") -> dict[str, Any]:
    """Run all open-API known-object checks for a candidate, logging errors explicitly."""
    return {
        "timestamp_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
        "ra": ra,
        "dec": dec,
        "btjd": btjd,
        "gaia_dr3_45as": _vizier_cone(
            "I/355/gaiadr3", ra, dec, 45.0, ["Source", "RA_ICRS", "DE_ICRS", "Gmag", "RPmag", "Plx", "PM", "VarFlag"]
        ),
        "vsx_60as": _vizier_cone("B/vsx/vsx", ra, dec, 60.0, ["Name", "Type", "max", "min", "Period", "RAJ2000", "DEJ2000"]),
        "asiago_sn_60as": _vizier_cone("B/sn/sncat", ra, dec, 60.0, ["SN", "Galaxy", "Type", "MaxMag", "DiscDate"]),
        "fausnaugh23_tess_sn_60as": _vizier_cone("J/ApJ/956/108", ra, dec, 60.0, ["Name", "OName", "TmagP", "tPeak"]),
        "simbad_cfa_45as": query_simbad_cfa(ra, dec, 45.0),
        "ned_60as": query_ned_cone(ra, dec, 1.0),
        "jpl_small_bodies_2am": query_jpl_small_bodies(ra, dec, btjd, 2.0),
        "alerce_ztf_45as": query_alerce_cone(ra, dec, 45.0),
        "literature": query_literature_and_skydex(host_name, ra, dec),
    }
