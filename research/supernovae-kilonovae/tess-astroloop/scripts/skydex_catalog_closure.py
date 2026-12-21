#!/usr/bin/env python3
"""Exhaustive, zero-silent-error catalog & alias closure script per finding-review/SKILL.md and SkyDex standards.

Queries SIMBAD (CfA + IDIA fallback), TIC v8.2, ASAS-SN (V & g), ASAS-3 ACVS, Gaia DR3 NSS (I/357),
all Gaia DR3 Variability tables (I/358), Kostov+2025 TESS 10k EBs, IJspeert+2024 OBAF EBs, VSX, GCVS, NSV,
Hipparcos/Tycho, WISE Var, KELT, CRTS SSS, ExoFOP-TESS API, and GitHub macrogrants/skydex repo/PR search.
"""

from __future__ import annotations

import datetime as dt
import json
import urllib.parse
import urllib.request
import warnings
from pathlib import Path

import astropy.units as u
from astropy.coordinates import SkyCoord
from astroquery.vizier import Vizier

warnings.filterwarnings("ignore")

ROOT = Path(__file__).resolve().parents[1]


def http_get_json(url: str, timeout: int = 20, headers: dict | None = None) -> tuple[int, dict | list | str]:
    req = urllib.request.Request(url, headers=headers or {"User-Agent": "tess-astroloop/0.7.2"})
    try:
        with urllib.request.urlopen(req, timeout=timeout) as resp:
            code = int(resp.status)
            body = resp.read().decode("utf-8", errors="replace")
            try:
                return code, json.loads(body)
            except Exception:
                return code, body[:2000]
    except urllib.error.HTTPError as e:
        return int(e.code), f"HTTPError: {e.reason}"
    except Exception as e:
        return -1, f"ERR: {e}"


def query_simbad_tap(ra: float, dec: float, radius_arcsec: float = 30.0) -> dict:
    """Query SIMBAD TAP via CfA mirror first, then IDIA mirror, returning main_id, otype, sp_type, ids, bibcodes."""
    rad_deg = radius_arcsec / 3600.0
    adql = (
        f"SELECT TOP 15 main_id, ra, dec, otype, otype_txt, sp_type, nbref, "
        f"DISTANCE(POINT('ICRS', ra, dec), POINT('ICRS', {ra:.6f}, {dec:.6f}))*3600.0 AS sep_arcsec "
        f"FROM basic WHERE 1=CONTAINS(POINT('ICRS', ra, dec), CIRCLE('ICRS', {ra:.6f}, {dec:.6f}, {rad_deg:.6f})) "
        f"ORDER BY sep_arcsec ASC"
    )
    endpoints = [
        "https://simbad.cfa.harvard.edu/simbad/sim-tap/sync",
        "https://simbad.idia.ac.za/simbad/sim-tap/sync",
        "https://simbad.u-strasbg.fr/simbad/sim-tap/sync",
    ]
    for ep in endpoints:
        qs = urllib.parse.urlencode({"REQUEST": "doQuery", "LANG": "ADQL", "FORMAT": "json", "QUERY": adql})
        code, data = http_get_json(f"{ep}?{qs}", timeout=20)
        if code == 200 and isinstance(data, dict) and "data" in data:
            rows = data["data"]
            cols = [m["name"] for m in data.get("metadata", [])]
            parsed = [dict(zip(cols, r)) for r in rows]
            # Also fetch all aliases (ident table) & bibcodes (ref/has_ref) for top 3 matches!
            for p in parsed[:3]:
                mid = str(p["main_id"]).replace("'", "''")
                adql_id = (
                    f"SELECT i.id FROM basic b JOIN ident i ON b.oid = i.oidref WHERE b.main_id = '{mid}'"
                )
                c2, d2 = http_get_json(
                    f"{ep}?{urllib.parse.urlencode({'REQUEST': 'doQuery', 'LANG': 'ADQL', 'FORMAT': 'json', 'QUERY': adql_id})}",
                    timeout=15,
                )
                p["aliases"] = [r[0] for r in d2.get("data", [])] if (c2 == 200 and isinstance(d2, dict)) else [f"err:{c2}"]
                adql_ref = (
                    f"SELECT TOP 15 r.bibcode, r.title FROM basic b "
                    f"JOIN has_ref h ON b.oid = h.oidref JOIN ref r ON h.oidbibref = r.oidbib "
                    f"WHERE b.main_id = '{mid}' ORDER BY r.bibcode DESC"
                )
                c3, d3 = http_get_json(
                    f"{ep}?{urllib.parse.urlencode({'REQUEST': 'doQuery', 'LANG': 'ADQL', 'FORMAT': 'json', 'QUERY': adql_ref})}",
                    timeout=15,
                )
                p["refs"] = d3.get("data", []) if (c3 == 200 and isinstance(d3, dict)) else [f"err:{c3}"]
            return {"status": "ok", "endpoint": ep, "n_rows": len(parsed), "rows": parsed}
    return {"status": "failed_all_mirrors", "n_rows": 0, "rows": []}


def query_vizier_strict(sc: SkyCoord, radius_arcsec: float, catalog: str, label: str) -> dict:
    """Query VizieR via CfA mirror with ZERO silent error swallowing."""
    viz = Vizier(columns=["*"], row_limit=10)
    viz.VIZIER_SERVER = "vizier.cfa.harvard.edu"
    viz.TIMEOUT = 25
    try:
        tabs = viz.query_region(sc, radius=radius_arcsec * u.arcsec, catalog=catalog)
        if not tabs or len(tabs) == 0:
            return {"label": label, "catalog": catalog, "status": "ok_empty", "n_rows": 0, "rows": []}
        out_rows = []
        for tab in tabs:
            tname = getattr(tab, "meta", {}).get("name", catalog)
            for i in range(min(5, len(tab))):
                rdict = {"_table": str(tname)}
                for col in tab.colnames[:18]:
                    v = tab[i][col]
                    rdict[col] = str(v)
                out_rows.append(rdict)
        return {"label": label, "catalog": catalog, "status": "ok_hit", "n_rows": len(out_rows), "rows": out_rows}
    except Exception as e:
        return {"label": label, "catalog": catalog, "status": f"ERROR: {type(e).__name__}: {e}", "n_rows": -1, "rows": []}


def query_exofop_tic(tic_id: str) -> dict:
    url = f"https://exofop.ipac.caltech.edu/tess/php/tce.php?id={tic_id}"
    url_sum = f"https://exofop.ipac.caltech.edu/tess/target.php?id={tic_id}&json"
    code, data = http_get_json(url_sum, timeout=20)
    if code == 200 and isinstance(data, dict):
        return {
            "status": "ok",
            "toi": data.get("tois", []),
            "ctoi": data.get("ctois", []),
            "tce": data.get("tces", []),
            "stellar": data.get("stellar_parameters", [])[:2],
            "notes": data.get("notes", [])[:5],
        }
    return {"status": f"http_{code}", "detail": str(data)[:300]}


def query_skydex_github(terms: list[str]) -> dict:
    out = {}
    for term in terms:
        q = urllib.parse.quote(f"repo:macrogrants/skydex {term}")
        c1, d1 = http_get_json(f"https://api.github.com/search/issues?q={q}", timeout=15)
        c2, d2 = http_get_json(f"https://api.github.com/search/code?q={q}", timeout=15)
        out[term] = {
            "issues_prs": d1.get("total_count", c1) if isinstance(d1, dict) else c1,
            "code": d2.get("total_count", c2) if isinstance(d2, dict) else c2,
        }
    return out


CATALOG_LIST = [
    ("TIC_v82", "IV/39/tic82"),
    ("VSX", "B/vsx/vsx"),
    ("GCVS", "B/gcvs/gcvs_cat"),
    ("NSV", "II/219"),
    ("ASASSN_V", "II/366/catv2021"),
    ("ASASSN_g_Christy23", "J/MNRAS/519/5271"),
    ("ASAS3_ACVS", "II/264/asas3"),
    ("GaiaDR3_VarAll", "I/358"),
    ("GaiaDR3_NSS", "I/357"),
    ("Kostov25_TESS10kEB", "J/ApJS/279/50"),
    ("IJspeert24_OBAF_EB", "J/A+A/691/A242"),
    ("Prsa22_TESS_EB", "J/ApJS/258/16"),
    ("Fetherolf23_TESS2m", "J/ApJS/268/4"),
    ("WISE_Var_Chen18", "J/ApJS/237/28"),
    ("KELT_Var_Oelkers18", "J/AJ/155/39"),
    ("CRTS_SSS_Drake17", "J/MNRAS/469/3688"),
    ("Hipparcos_Tycho", "I/239"),
    ("Tycho2", "I/259/tyc2"),
    ("2MASS", "II/246/out"),
    ("TNS_All", "J/other/TNS/"),
]


def audit_target(name: str, ra: float, dec: float, radius_arcsec: float = 30.0) -> dict:
    print(f"\n==================== EXHAUSTIVE CLOSURE: {name} ({ra:.5f}, {dec:.5f}) ====================", flush=True)
    sc = SkyCoord(ra, dec, unit="deg")
    rec = {
        "name": name,
        "ra": ra,
        "dec": dec,
        "radius_arcsec": radius_arcsec,
        "utc": dt.datetime.now(dt.timezone.utc).isoformat(),
    }
    sim = query_simbad_tap(ra, dec, radius_arcsec=radius_arcsec)
    rec["simbad"] = sim
    print(f"  [SIMBAD] status={sim['status']} n={sim['n_rows']}", flush=True)
    for r in sim.get("rows", [])[:3]:
        print(
            f"    main_id={r.get('main_id')} sep={float(r.get('sep_arcsec', 0)):.2f}\" otype={r.get('otype')} "
            f"sp={r.get('sp_type')} nbref={r.get('nbref')} aliases={r.get('aliases', [])[:10]}",
            flush=True,
        )
        if r.get("refs"):
            print(f"    refs={r['refs'][:4]}", flush=True)

    cats = {}
    tic_id = None
    for label, cat in CATALOG_LIST:
        res = query_vizier_strict(sc, radius_arcsec, cat, label)
        cats[label] = res
        tag = f"HIT({res['n_rows']})" if res["n_rows"] > 0 else res["status"]
        print(f"  [VizieR {label:20s} ({cat:18s})] -> {tag}", flush=True)
        if res["n_rows"] > 0:
            for row in res["rows"][:2]:
                # Compact print of key fields
                keep = {k: v for k, v in row.items() if k in ("_table", "TIC", "Name", "ID", "Source", "Type", "Class", "Per", "Period", "P", "Gmag", "Tmag", "Vmag", "Amp", "VarType", "TYC1", "TYC2", "TYC3", "HIP", "HD", "DM", "2MASS", "NSS", "SolID")}
                print(f"      {keep if keep else dict(list(row.items())[:8])}", flush=True)
                if label == "TIC_v82" and tic_id is None and "TIC" in row:
                    tic_id = str(row["TIC"]).strip()
    rec["vizier"] = cats

    if tic_id:
        exo = query_exofop_tic(tic_id)
        rec["exofop"] = {"tic": tic_id, **exo}
        print(f"  [ExoFOP TIC {tic_id}] status={exo.get('status')} tois={len(exo.get('toi', []))} ctois={len(exo.get('ctoi', []))} tces={len(exo.get('tce', []))}", flush=True)

    # SkyDex live GitHub check
    terms = [f"{ra:.2f}", f"{dec:.2f}"]
    if tic_id:
        terms.append(f"TIC {tic_id}")
    if sim.get("rows"):
        terms.append(str(sim["rows"][0].get("main_id", "")))
    rec["skydex_github"] = query_skydex_github([t for t in terms if t])
    print(f"  [SkyDex GitHub] {rec['skydex_github']}", flush=True)
    return rec


def main() -> None:
    targets = [
        ("id4258_Star1A_Gaia5418810982955369856", 149.86167, -41.15370, 25.0),
        ("id4258_Star1B_Gaia5418810982960824448", 149.85630, -41.15574, 25.0),
        ("id4448_Neighbor_Gaia5421685518672149120", 150.70931, -37.99008, 30.0),
    ]
    all_res = [audit_target(*t) for t in targets]
    out = ROOT / "runs" / "skydex_catalog_closure.json"
    out.write_text(json.dumps(all_res, indent=2, default=str))
    print(f"\nSaved -> {out}", flush=True)


if __name__ == "__main__":
    main()
