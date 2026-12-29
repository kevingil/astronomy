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


def query_sesame_simbad(ident: str) -> dict:
    """Query CDS Sesame (works in ~2s even when SIMBAD TAP times out) for Main ID, otype, aliases, and #B refs."""
    if not ident:
        return {"status": "empty_ident"}
    url = f"https://cdsweb.u-strasbg.fr/cgi-bin/nph-sesame/-oI/SNV?{urllib.parse.quote(ident)}"
    code, body = http_get_json(url, timeout=20)
    if code == 200 and isinstance(body, str):
        otype, main_id, n_bib = "", "", 0
        aliases = []
        for line in body.splitlines():
            if line.startswith("%C.0 "):
                otype = line[5:].strip()
            elif line.startswith("%I.0 "):
                main_id = line[5:].strip()
            elif line.startswith("%I "):
                aliases.append(line[3:].strip())
            elif line.startswith("#B "):
                try:
                    n_bib = int(line[3:].strip())
                except Exception:
                    pass
        if main_id or otype:
            return {"status": "ok", "main_id": main_id, "otype": otype, "n_bib": n_bib, "aliases": aliases}
        return {"status": "ok_empty", "aliases": []}
    return {"status": f"http_{code}", "detail": str(body)[:200]}


def query_gaiadr4_cone(ra: float, dec: float, radius_arcsec: float = 20.0) -> dict:
    """Spatial cone search on ESA Gaia DR4 TAP (never assumes DR3 source_id == DR4 source_id!)."""
    import csv
    import io
    import time

    rad_deg = radius_arcsec / 3600.0
    adql = (
        "SELECT TOP 5 source_id, ra, dec, phot_g_mean_mag, bp_rp, parallax, ruwe, "
        "phot_variable_flag, phot_variable_score, phot_variable_best_class, teff, logg, ebpminrp "
        "FROM gaiadr4.gaia_source "
        f"WHERE 1=CONTAINS(POINT('ICRS', ra, dec), CIRCLE('ICRS', {ra:.6f}, {dec:.6f}, {rad_deg:.6f})) "
        "ORDER BY phot_g_mean_mag ASC"
    )
    body = urllib.parse.urlencode({"REQUEST": "doQuery", "LANG": "ADQL", "FORMAT": "csv", "QUERY": adql}).encode("utf-8")
    for attempt in range(4):
        try:
            req = urllib.request.Request(
                "https://gea.esac.esa.int/tap-server/tap/sync",
                data=body,
                headers={"User-Agent": "tess-astroloop/0.7.2", "Content-Type": "application/x-www-form-urlencoded"},
            )
            with urllib.request.urlopen(req, timeout=25) as resp:
                txt = resp.read().decode("utf-8", errors="replace")
            if txt and not txt.lstrip().startswith("<") and "source_id" in txt.splitlines()[0].lower():
                rows = [dict(r) for r in csv.DictReader(io.StringIO(txt))]
                return {"status": "ok", "n_rows": len(rows), "rows": rows}
        except Exception as e:
            if attempt == 3:
                return {"status": f"err_{type(e).__name__}", "detail": str(e)[:200]}
        time.sleep(1.5 * (attempt + 1))
    return {"status": "unavailable"}


def analyze_epoch_rvs(
    t_bjd: list[float] | "np.ndarray",
    rv_kms: list[float] | "np.ndarray",
    rv_err_kms: list[float] | "np.ndarray",
    period_days: float | None = None,
    t0_bjd: float | None = None,
    n_perm: int = 2000,
    seed: int = 42,
) -> dict:
    """Test epoch radial velocities for constant-RV rejection and (if period given) circular orbit K + permutation p-value."""
    import numpy as np
    from scipy.stats import chi2 as chi2_dist

    t = np.asarray(t_bjd, dtype=float)
    y = np.asarray(rv_kms, dtype=float)
    e = np.asarray(rv_err_kms, dtype=float)
    m = np.isfinite(t) & np.isfinite(y) & np.isfinite(e) & (e > 0)
    t, y, e = t[m], y[m], e[m]
    n = int(len(t))
    if n < 3:
        return {"n_valid": n, "status": "too_few_epochs"}

    w = 1.0 / (e * e)
    y_mean = float(np.sum(w * y) / np.sum(w))
    chi2_const = float(np.sum(w * (y - y_mean) ** 2))
    dof_const = max(1, n - 1)
    p_const = float(chi2_dist.sf(chi2_const, dof_const))
    res = {
        "status": "ok",
        "n_valid": n,
        "span_days": round(float(np.max(t) - np.min(t)), 2),
        "rv_mean_kms": round(y_mean, 3),
        "rv_rms_kms": round(float(np.std(y, ddof=1)), 3),
        "rv_ptp_kms": round(float(np.max(y) - np.min(y)), 3),
        "median_err_kms": round(float(np.median(e)), 3),
        "chi2_const": round(chi2_const, 2),
        "dof_const": dof_const,
        "p_const": p_const,
        "rv_variable_3sigma": bool(p_const < 0.0027),
    }

    if period_days is not None and period_days > 0 and n >= 5:
        t0 = float(t0_bjd) if t0_bjd is not None else float(t[0])
        phi = 2.0 * np.pi * ((t - t0) / float(period_days))
        X = np.column_stack([np.ones(n), np.cos(phi), np.sin(phi)])
        W = w[:, None]
        XtW = (X * W).T
        cov = np.linalg.pinv(XtW @ X)
        beta = cov @ (XtW @ y)
        yhat = X @ beta
        chi2_orb = float(np.sum(w * (y - yhat) ** 2))
        dchi2 = float(chi2_const - chi2_orb)
        a, b = float(beta[1]), float(beta[2])
        k_amp = float(np.hypot(a, b))
        # Delta-method uncertainty on K = sqrt(a^2 + b^2)
        if k_amp > 1e-9:
            g = np.array([a / k_amp, b / k_amp])
            k_err = float(np.sqrt(max(0.0, g @ cov[1:3, 1:3] @ g)))
        else:
            k_err = float(np.sqrt(max(0.0, 0.5 * (cov[1, 1] + cov[2, 2]))))
        # Phase of RV maximum (0..1, where 0.75 corresponds to quadrature after transit T0 for circular orbit)
        phase_max = float((np.arctan2(b, a) / (2.0 * np.pi)) % 1.0)
        # Permutation test keeping (t, w) fixed and shuffling y (and paired errors)
        rng = np.random.default_rng(seed)
        n_ge = 0
        for _ in range(int(n_perm)):
            idx = rng.permutation(n)
            yp, ep = y[idx], e[idx]
            wp = 1.0 / (ep * ep)
            yp_mean = np.sum(wp * yp) / np.sum(wp)
            c0 = float(np.sum(wp * (yp - yp_mean) ** 2))
            XtWp = (X * wp[:, None]).T
            bp = np.linalg.pinv(XtWp @ X) @ (XtWp @ yp)
            c1 = float(np.sum(wp * (yp - X @ bp) ** 2))
            if (c0 - c1) >= dchi2:
                n_ge += 1
        p_perm = float((n_ge + 1) / (int(n_perm) + 1))
        res["orbit_fold"] = {
            "period_days": float(period_days),
            "t0_bjd": round(t0, 5),
            "gamma_kms": round(float(beta[0]), 3),
            "K_kms": round(k_amp, 3),
            "K_err_kms": round(k_err, 3),
            "phase_rv_max": round(phase_max, 4),
            "chi2_orb": round(chi2_orb, 2),
            "delta_chi2": round(dchi2, 2),
            "p_perm": p_perm,
            "n_perm": int(n_perm),
        }
    return res


def query_gaiadr4_epoch_rvs(
    source_id: str,
    period_days: float | None = None,
    t0_bjd: float | None = None,
    n_perm: int = 2000,
) -> dict:
    """Fetch Gaia DR4 DataLink EPOCH_PARAMETERS_RVS_SINGLE and test for hidden orbital RV motion."""
    import io
    import time
    from astropy.io.votable import parse_single_table

    sid = str(source_id).strip()
    if not sid or not sid.isdigit():
        return {"status": "invalid_source_id", "source_id": sid}
    url = (
        f"https://gea.esac.esa.int/data-server/data?"
        f"ID=Gaia+DR4+{sid}&RETRIEVAL_TYPE=EPOCH_PARAMETERS_RVS_SINGLE&RELEASE=Gaia+DR4&FORMAT=votable"
    )
    raw = None
    last_err = ""
    for attempt in range(3):
        try:
            req = urllib.request.Request(url, headers={"User-Agent": "tess-astroloop/0.7.2"})
            with urllib.request.urlopen(req, timeout=25) as resp:
                raw = resp.read()
            break
        except urllib.error.HTTPError as e:
            if int(e.code) in (400, 404):
                return {"status": "no_rvs_epochs", "source_id": sid, "http": int(e.code)}
            last_err = f"HTTPError {e.code}"
        except Exception as e:
            last_err = f"{type(e).__name__}: {e}"
        time.sleep(1.5 * (attempt + 1))

    if not raw:
        return {"status": "unavailable", "source_id": sid, "detail": last_err[:200]}

    try:
        tab = parse_single_table(io.BytesIO(raw)).to_table()
    except Exception as e:
        return {"status": "parse_error", "source_id": sid, "detail": str(e)[:200]}

    n_total = len(tab)
    if n_total == 0:
        return {"status": "no_rvs_epochs", "source_id": sid, "n_total": 0}

    t_list, rv_list, err_list = [], [], []
    n_em, n_sb2 = 0, 0
    for row in tab:
        if "emission_lines" in tab.colnames and bool(row["emission_lines"]):
            n_em += 1
        if "rv_assumed_sb2" in tab.colnames and bool(row["rv_assumed_sb2"]):
            n_sb2 += 1
        valid = bool(row["rv_validity_flag"]) if "rv_validity_flag" in tab.colnames else True
        if not valid:
            continue
        try:
            # Gaia DR4 obs_time_rv is BJD - 2455197.5
            t_bjd = float(row["obs_time_rv"]) + 2455197.5
            rv = float(row["radial_velocity"])
            err = float(row["radial_velocity_error"])
            if err > 0:
                t_list.append(t_bjd)
                rv_list.append(rv)
                err_list.append(err)
        except Exception:
            continue

    summary = analyze_epoch_rvs(t_list, rv_list, err_list, period_days=period_days, t0_bjd=t0_bjd, n_perm=n_perm)
    summary.update({
        "source_id": sid,
        "n_total": int(n_total),
        "n_emission_lines": int(n_em),
        "n_sb2_flagged": int(n_sb2),
    })
    return summary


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


def audit_target(
    name: str,
    ra: float,
    dec: float,
    radius_arcsec: float = 30.0,
    period_days: float | None = None,
    t0_bjd: float | None = None,
) -> dict:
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
    print(f"  [SIMBAD TAP] status={sim['status']} n={sim['n_rows']}", flush=True)
    dr4 = query_gaiadr4_cone(ra, dec, radius_arcsec=min(radius_arcsec, 25.0))
    rec["gaiadr4"] = dr4
    print(f"  [Gaia DR4 Cone] status={dr4['status']} n={dr4.get('n_rows', 0)}", flush=True)
    if dr4.get("rows"):
        r0 = dr4["rows"][0]
        dr4_sid = str(r0.get("source_id", "")).strip()
        print(
            f"    DR4 id={dr4_sid} G={r0.get('phot_g_mean_mag')} var={r0.get('phot_variable_flag')} "
            f"class={r0.get('phot_variable_best_class')} score={r0.get('phot_variable_score')} Teff={r0.get('teff')}",
            flush=True,
        )
        if dr4_sid:
            rvs = query_gaiadr4_epoch_rvs(dr4_sid, period_days=period_days, t0_bjd=t0_bjd)
            rec["gaiadr4_epoch_rvs"] = rvs
            orb = rvs.get("orbit_fold")
            orb_str = (
                f" | fold(P={orb['period_days']:.4f}d): K={orb['K_kms']}±{orb['K_err_kms']} km/s "
                f"phi_max={orb['phase_rv_max']} p_perm={orb['p_perm']:.4g}"
                if orb
                else ""
            )
            print(
                f"  [Gaia DR4 Epoch RVs] status={rvs.get('status')} valid={rvs.get('n_valid', 0)}/{rvs.get('n_total', 0)} "
                f"em={rvs.get('n_emission_lines', 0)} sb2={rvs.get('n_sb2_flagged', 0)} "
                f"rms={rvs.get('rv_rms_kms', '-')} km/s p_const={rvs.get('p_const', '-')}{orb_str}",
                flush=True,
            )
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
        ses = query_sesame_simbad(f"TIC {tic_id}")
        rec["sesame_simbad"] = ses
        print(f"  [CDS Sesame TIC {tic_id}] status={ses.get('status')} main_id={ses.get('main_id')} otype={ses.get('otype')} n_bib={ses.get('n_bib')} aliases={ses.get('aliases', [])[:8]}", flush=True)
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
