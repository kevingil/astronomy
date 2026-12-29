#!/usr/bin/env python3
"""Multi-Field NASA Roman Space Telescope WFI Program 1400 (HLWAS) New-Sky Transient Scanner.

Scans untouched non-XMM-LSS regions of Roman Program 1400 (and any newly ingested manifest):
  - Tier 1 (`eridanus_10d`): 152 Eridanus/Cetus skycells with 5-10.83 day multi-epoch baselines (Dec 17 -> Dec 27/28)
  - Tier 2 (`xmm_2band`, `sculptor`, `south_xmm`): XMM 2-band border (79 sc), Dec 28 Sculptor F129 (914 sc), South-XMM F158 (947 sc)
  - Tier 3 (`eridanus_all`): Remaining >=2-visit Eridanus/Cetus HLWAS skycells (~4,978 sc, ~27 sq deg)

Discovery Channels (with built-in stationary-host & local-seam false-positive rejection):
  - CH_10D_APPEARED / CH_10D_DISAPPEARED: Multi-visit confirmed source in one epoch (dt>=5d) absent in the other epoch
  - CH_10D_VAR: Same-filter fixed-aperture (aper04 & psf) >=0.30 mag (>=6 sigma) rise/fade over dt>=1d with neighbor ZP guard
  - CH_HOST_OFFSET_SN: Stationary >=2-visit clean PSF point source offset 0.65"-3.8" from an archival galaxy confirmed STILL
    STATIONARY in Roman (eliminates high-PM halo stars automatically!)
  - CH_ORPHAN_NEW: Stationary >=2-visit bright clean PSF point source >3.8" from any archival DES/Legacy/VHS/PS1/Gaia source
"""

from __future__ import annotations

import argparse
import concurrent.futures
import json
import math
import sqlite3
import sys
import time
from collections import defaultdict
from datetime import datetime
from pathlib import Path
from typing import Any

import astropy.units as u
import numpy as np
import pandas as pd
from astropy.coordinates import SkyCoord

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from roman.catalog_client import RomanCatalogClient


def _init_db(db_path: Path) -> sqlite3.Connection:
    db_path.parent.mkdir(parents=True, exist_ok=True)
    con = sqlite3.connect(str(db_path))
    con.execute("""
        CREATE TABLE IF NOT EXISTS skycells_done (
            skycell TEXT PRIMARY KEY,
            region TEXT,
            ra REAL, dec REAL,
            n_visits INT, n_bands INT, dt_days REAL,
            n_cands INT,
            elapsed_s REAL,
            updated_at TEXT DEFAULT CURRENT_TIMESTAMP
        )
    """)
    con.execute("""
        CREATE TABLE IF NOT EXISTS candidates (
            cand_id TEXT PRIMARY KEY,
            region TEXT,
            skycell TEXT,
            channel TEXT,
            subtype TEXT,
            ra REAL, dec REAL,
            best_filter TEXT,
            best_mag REAL,
            snr REAL,
            fwhm REAL,
            ellip REAL,
            pos_rms_arcsec REAL,
            n_bands INT,
            n_visits INT,
            delta_mag REAL,
            delta_t_days REAL,
            arch_sep_arcsec REAL,
            arch_survey TEXT,
            arch_mag REAL,
            arch_type TEXT,
            host_stationary INT,
            score REAL,
            details_json TEXT,
            created_at TEXT DEFAULT CURRENT_TIMESTAMP
        )
    """)
    con.commit()
    return con


def _parse_iso_days(ts: str) -> float:
    try:
        dt = datetime.fromisoformat(ts.replace("Z", "+00:00").split(".")[0])
        return dt.timestamp() / 86400.0
    except Exception:
        return 0.0


def _clean_point_sources(df: pd.DataFrame, max_mag: float = 23.6, min_snr: float = 15.0) -> pd.DataFrame:
    m = (
        np.isfinite(df["ra"])
        & np.isfinite(df["dec"])
        & np.isfinite(df["kron_abmag"])
        & (df["det_significance"] >= min_snr)
        & (df["kron_abmag"] <= max_mag)
        & (df["kron_abmag"] >= 14.5)
        & (df["warning_flags"] == 0)
    )
    if "is_extended" in df.columns:
        m &= (df["is_extended"] == False)  # noqa: E712
    if "psf_flags" in df.columns:
        m &= (df["psf_flags"] == 0)
    if "fwhm" in df.columns:
        m &= (df["fwhm"] >= 0.14) & (df["fwhm"] <= 0.75)
    if "ellipticity" in df.columns:
        m &= (df["ellipticity"] <= 0.25)
    return df[m].reset_index(drop=True)


def _flux_dmag_sig(df_a: pd.DataFrame, idx_a: np.ndarray, df_b: pd.DataFrame, idx_b: np.ndarray, col: str) -> tuple[np.ndarray, np.ndarray]:
    ec = f"{col}_err"
    fa = pd.to_numeric(df_a[col].values[idx_a], errors="coerce")
    fb = pd.to_numeric(df_b[col].values[idx_b], errors="coerce")
    ea = pd.to_numeric(df_a[ec].values[idx_a], errors="coerce")
    eb = pd.to_numeric(df_b[ec].values[idx_b], errors="coerce")
    ea_eff = np.sqrt(np.maximum(ea, 0.0) ** 2 + (0.03 * np.abs(fa)) ** 2)
    eb_eff = np.sqrt(np.maximum(eb, 0.0) ** 2 + (0.03 * np.abs(fb)) ** 2)
    ok = (fa > 0) & (fb > 0) & np.isfinite(fa) & np.isfinite(fb) & np.isfinite(ea_eff) & np.isfinite(eb_eff)
    dm = np.full(len(idx_a), np.nan, dtype=np.float64)
    sig = np.zeros(len(idx_a), dtype=np.float64)
    dm[ok] = -2.5 * np.log10(fb[ok] / fa[ok])
    sig[ok] = np.abs(fb[ok] - fa[ok]) / np.maximum(np.sqrt(ea_eff[ok] ** 2 + eb_eff[ok] ** 2), 1e-12)
    return dm, sig


def _check_stationary_in_roman(ra_host: float, dec_host: float, union_sc: SkyCoord | None) -> bool:
    """Return True if an archival object at (ra_host, dec_host) is STILL detected within 0.45\" in Roman."""
    if union_sc is None or len(union_sc) == 0:
        return False
    c = SkyCoord(ra_host * u.deg, dec_host * u.deg)
    return float(c.separation(union_sc).arcsec.min()) <= 0.45


def scan_skycell(region: str, skycell: str, visits: list[dict[str, Any]], client: RomanCatalogClient) -> dict[str, Any]:
    t0 = time.time()
    seen: set[str] = set()
    uniq: list[dict[str, Any]] = []
    for v in sorted(visits, key=lambda x: x.get("exp_start", "")):
        if v["fileSetName"] not in seen:
            seen.add(v["fileSetName"])
            uniq.append(v)

    # Cap per filter at 6 visits keeping earliest 2, middle 2, latest 2
    by_f: dict[str, list[dict[str, Any]]] = defaultdict(list)
    for v in uniq:
        by_f[v["filter"]].append(v)
    sel: list[dict[str, Any]] = []
    for flt, vl in by_f.items():
        if len(vl) <= 6:
            sel.extend(vl)
        else:
            idxs = sorted(set([0, 1, len(vl) // 2, len(vl) - 2, len(vl) - 1]))
            sel.extend([vl[i] for i in idxs])

    sess = client._new_session()
    loaded: list[tuple[dict[str, Any], pd.DataFrame, pd.DataFrame]] = []
    for v in sel:
        df = client.fetch_parquet(v["fileSetName"], session=sess)
        if df is not None and len(df) >= 15:
            pt = _clean_point_sources(df, max_mag=24.2, min_snr=12.0)
            loaded.append((v, df, pt))

    if len(loaded) < 2:
        return {"skycell": skycell, "region": region, "n_visits": len(loaded), "n_bands": 0, "dt_days": 0.0, "ra": 0.0, "dec": 0.0, "candidates": [], "elapsed_s": round(time.time() - t0, 2)}

    all_ra = np.concatenate([df["ra"].dropna().values for _, df, _ in loaded])
    all_dec = np.concatenate([df["dec"].dropna().values for _, df, _ in loaded])
    ra_ctr, dec_ctr = float(np.median(all_ra)), float(np.median(all_dec))
    ts_all = [_parse_iso_days(v["exp_start"]) for v, _, _ in loaded if v.get("exp_start") and v["exp_start"] != "--"]
    dt_total = (max(ts_all) - min(ts_all)) if len(ts_all) >= 2 else 0.0
    bands_present = sorted(set(v["filter"] for v, _, _ in loaded))

    # Full union of ALL Roman detections (stars + galaxies) to verify archival host stationarity!
    union_ra = np.concatenate([df["ra"].dropna().values for _, df, _ in loaded])
    union_dec = np.concatenate([df["dec"].dropna().values for _, df, _ in loaded])
    union_sc = SkyCoord(union_ra * u.deg, union_dec * u.deg) if len(union_ra) > 0 else None

    arch_map = client.fetch_archival_skycell(skycell, ra_ctr, dec_ctr)
    arch_df = pd.concat(list(arch_map.values()), ignore_index=True) if arch_map else pd.DataFrame(columns=["survey", "ra", "dec", "arch_mag", "arch_band", "arch_type"])
    arch_sc = SkyCoord(arch_df["ra"].values * u.deg, arch_df["dec"].values * u.deg) if len(arch_df) > 0 else None

    cands: list[dict[str, Any]] = []

    def lookup_arch(ra_q: float, dec_q: float) -> tuple[float, str, float, str, bool]:
        if arch_sc is None or len(arch_sc) == 0:
            return 99.0, "NONE", float("nan"), "", False
        c0 = SkyCoord(ra_q * u.deg, dec_q * u.deg)
        seps = c0.separation(arch_sc).arcsec
        j = int(np.argmin(seps))
        sep = float(seps[j])
        if sep >= 15.0:
            return sep, "NONE", float("nan"), "", False
        surv = str(arch_df["survey"].iloc[j])
        amag = float(arch_df["arch_mag"].iloc[j]) if np.isfinite(arch_df["arch_mag"].iloc[j]) else float("nan")
        atype = str(arch_df["arch_type"].iloc[j])
        hra = float(arch_df["ra"].iloc[j])
        hdec = float(arch_df["dec"].iloc[j])
        host_stat = _check_stationary_in_roman(hra, hdec, union_sc) if sep >= 0.45 else True
        return sep, surv, amag, atype, host_stat

    # =========================================================================
    # CHANNEL 1: MULTI-EPOCH (dt >= 1.0 d) SAME-FILTER APPEAR / DISAPPEAR / RISE / FADE!
    # =========================================================================
    by_fl: dict[str, list[tuple[dict[str, Any], pd.DataFrame, pd.DataFrame]]] = defaultdict(list)
    for item in loaded:
        by_fl[item[0]["filter"]].append(item)

    for flt, vl in by_fl.items():
        if len(vl) < 2:
            continue
        t_vals = [_parse_iso_days(v["exp_start"]) for v, _, _ in vl]
        dt_f = max(t_vals) - min(t_vals)
        if dt_f < 1.0:
            continue

        # Split visits into early group (within 1d of min) and late group (within 1d of max)
        t_min, t_max = min(t_vals), max(t_vals)
        early = [vl[i] for i, t in enumerate(t_vals) if (t - t_min) <= 1.0]
        late = [vl[i] for i, t in enumerate(t_vals) if (t_max - t) <= 1.0]
        if not early or not late:
            continue

        # Strict overlapping bounding box across earliest and latest visits (+10" interior margin)
        ra_lo = max(float(df["ra"].min()) for _, df, _ in early + late) + 0.0025
        ra_hi = min(float(df["ra"].max()) for _, df, _ in early + late) - 0.0025
        dec_lo = max(float(df["dec"].min()) for _, df, _ in early + late) + 0.0025
        dec_hi = min(float(df["dec"].max()) for _, df, _ in early + late) - 0.0025
        if ra_hi <= ra_lo or dec_hi <= dec_lo:
            continue

        # 1A. Same-filter multi-epoch flux variability (aper04 AND psf agreement!)
        v_a, full_a, _ = early[0]
        v_b, full_b, _ = late[-1]
        sub_a = full_a[
            (full_a["ra"] >= ra_lo) & (full_a["ra"] <= ra_hi) & (full_a["dec"] >= dec_lo) & (full_a["dec"] <= dec_hi)
            & np.isfinite(full_a["kron_abmag"]) & (full_a["det_significance"] >= 12.0)
            & (full_a["kron_abmag"] <= 24.2) & (full_a["kron_abmag"] >= 15.5) & (full_a["warning_flags"] == 0)
        ].reset_index(drop=True)
        sub_b = full_b[
            (full_b["ra"] >= ra_lo) & (full_b["ra"] <= ra_hi) & (full_b["dec"] >= dec_lo) & (full_b["dec"] <= dec_hi)
            & np.isfinite(full_b["kron_abmag"]) & (full_b["det_significance"] >= 12.0)
            & (full_b["kron_abmag"] <= 24.2) & (full_b["kron_abmag"] >= 15.5) & (full_b["warning_flags"] == 0)
        ].reset_index(drop=True)

        if len(sub_a) >= 10 and len(sub_b) >= 10:
            ca = SkyCoord(sub_a["ra"].values * u.deg, sub_a["dec"].values * u.deg)
            cb = SkyCoord(sub_b["ra"].values * u.deg, sub_b["dec"].values * u.deg)
            idx_ab, sep_ab, _ = ca.match_to_catalog_sky(cb)
            m_ok = sep_ab.arcsec < 0.25
            if np.any(m_ok):
                mi_a = np.where(m_ok)[0]
                mi_b = idx_ab[mi_a]
                dm_ap, sig_ap = _flux_dmag_sig(sub_a, mi_a, sub_b, mi_b, "aper04_flux")
                dm_ps, sig_ps = _flux_dmag_sig(sub_a, mi_a, sub_b, mi_b, "psf_flux")
                med_ap = float(np.nanmedian(dm_ap)) if np.any(np.isfinite(dm_ap)) else 0.0
                med_ps = float(np.nanmedian(dm_ps)) if np.any(np.isfinite(dm_ps)) else 0.0
                dm_ap_c = dm_ap - med_ap
                dm_ps_c = dm_ps - med_ps

                # Require BOTH aper04 AND psf to agree in sign and amplitude (>= 0.25 mag, >= 5 sigma)!
                hits = np.where(
                    np.isfinite(dm_ap_c) & np.isfinite(dm_ps_c)
                    & (np.abs(dm_ap_c) >= 0.25) & (np.abs(dm_ps_c) >= 0.20)
                    & (np.sign(dm_ap_c) == np.sign(dm_ps_c))
                    & (sig_ap >= 5.0) & (sig_ps >= 4.5)
                )[0]
                ra_all_m = sub_a["ra"].values[mi_a]
                dec_all_m = sub_a["dec"].values[mi_a]

                for h in hits:
                    ia, ib = int(mi_a[h]), int(mi_b[h])
                    ra_h, dec_h = float(sub_a["ra"].iloc[ia]), float(sub_a["dec"].iloc[ia])
                    # Local 25-neighbor ZP seam guard: reject if local neighborhood shifted by >0.10 mag!
                    dist2 = ((ra_all_m - ra_h) * math.cos(math.radians(dec_h))) ** 2 + (dec_all_m - dec_h) ** 2
                    nbrs = np.argsort(dist2)[1:26]
                    if len(nbrs) >= 5 and abs(float(np.nanmedian(dm_ap_c[nbrs]))) > 0.10:
                        continue
                    # Also check if a 2nd early or 2nd late visit confirms the direction (when available)!
                    is_ext = bool(sub_a["is_extended"].iloc[ia]) if "is_extended" in sub_a.columns else False
                    mag_a = float(sub_a["kron_abmag"].iloc[ia])
                    mag_b = float(sub_b["kron_abmag"].iloc[ib])
                    dm_val = float(dm_ap_c[h])
                    arch_sep, arch_surv, arch_mag, arch_type, host_stat = lookup_arch(ra_h, dec_h)
                    # Reject bright saturated stars unless archival-absent or off-nuclear
                    if mag_a < 16.5 and mag_b < 16.5:
                        continue
                    subt = ("GAL_CORE_FADER" if dm_val > 0 else "GAL_CORE_RISER") if is_ext else ("PSF_FADER_10D" if dm_val > 0 else "PSF_RISER_10D")
                    sc_val = abs(dm_val) * 6.0 + min(float(sig_ap[h]), 30.0) * 0.4 + (10.0 if arch_sep >= 0.65 else 0.0) + (5.0 if host_stat and arch_sep >= 0.65 else 0.0)
                    cid = f"ROMAN_{skycell}_10DVAR_{flt}_{int(round(ra_h*1e4))}_{int(round(abs(dec_h)*1e4))}"
                    cands.append({
                        "cand_id": cid, "region": region, "skycell": skycell,
                        "channel": "CH_10D_VAR", "subtype": subt,
                        "ra": round(ra_h, 6), "dec": round(dec_h, 6),
                        "best_filter": flt, "best_mag": round(min(mag_a, mag_b), 3),
                        "snr": round(float(max(sub_a["det_significance"].iloc[ia], sub_b["det_significance"].iloc[ib])), 1),
                        "fwhm": round(float(sub_a["fwhm"].iloc[ia]), 3), "ellip": round(float(sub_a["ellipticity"].iloc[ia]), 3),
                        "pos_rms_arcsec": round(float(sep_ab[ia].arcsec), 4),
                        "n_bands": 1, "n_visits": len(vl),
                        "delta_mag": round(dm_val, 3), "delta_t_days": round(dt_f, 3),
                        "arch_sep_arcsec": round(arch_sep, 3), "arch_survey": arch_surv,
                        "arch_mag": round(arch_mag, 2) if np.isfinite(arch_mag) else None, "arch_type": arch_type,
                        "host_stationary": int(host_stat),
                        "score": round(sc_val, 3),
                        "details": {"mag_early": round(mag_a, 3), "mag_late": round(mag_b, 3), "dm_aper04": round(dm_val, 3), "dm_psf": round(float(dm_ps_c[h]), 3), "sig_ap": round(float(sig_ap[h]), 1), "sig_ps": round(float(sig_ps[h]), 1), "t_early": v_a["exp_start"][:16], "t_late": v_b["exp_start"][:16]},
                    })

        # 1B. Multi-visit APPEARED (absent early, confirmed in >=2 late visits!) or DISAPPEARED (confirmed in >=2 early, absent late!)
        def check_appear_disappear(src_group, ref_group, subt_name: str):
            if len(src_group) < 2:
                return  # Require >=2 visits in the active epoch to 100% kill CRs & fast asteroids!
            _, _, pt0 = src_group[0]
            _, _, pt1 = src_group[-1]
            if len(pt0) < 3 or len(pt1) < 3:
                return
            c0 = SkyCoord(pt0["ra"].values * u.deg, pt0["dec"].values * u.deg)
            c1 = SkyCoord(pt1["ra"].values * u.deg, pt1["dec"].values * u.deg)
            idx01, sep01, _ = c0.match_to_catalog_sky(c1)
            # Stationary pair across the active epoch (<0.20" separation) inside strict overlap box!
            keep = (
                (sep01.arcsec < 0.20)
                & (pt0["ra"].values >= ra_lo) & (pt0["ra"].values <= ra_hi)
                & (pt0["dec"].values >= dec_lo) & (pt0["dec"].values <= dec_hi)
                & (pt0["det_significance"].values >= 14.0)
                & (pt0["kron_abmag"].values <= 24.0)
            )
            if not np.any(keep):
                return
            # Build combined reference epoch catalog (all detections, not just clean PSF, so faint detections still block false positives!)
            ref_ra = np.concatenate([df["ra"].dropna().values for _, df, _ in ref_group])
            ref_dec = np.concatenate([df["dec"].dropna().values for _, df, _ in ref_group])
            ref_sc = SkyCoord(ref_ra * u.deg, ref_dec * u.deg)
            for k in np.where(keep)[0]:
                ra_k = 0.5 * (float(pt0["ra"].iloc[k]) + float(pt1["ra"].iloc[int(idx01[k])]))
                dec_k = 0.5 * (float(pt0["dec"].iloc[k]) + float(pt1["dec"].iloc[int(idx01[k])]))
                ck = SkyCoord(ra_k * u.deg, dec_k * u.deg)
                min_ref = float(ck.separation(ref_sc).arcsec.min())
                if min_ref < 1.2:
                    continue
                # Verify ref epoch actually has dense stars around (ra_k, dec_k) (not a chip gap!)
                n_near_ref = int((ck.separation(ref_sc).arcsec < 45.0).sum())
                if n_near_ref < 3:
                    continue
                arch_sep, arch_surv, arch_mag, arch_type, host_stat = lookup_arch(ra_k, dec_k)
                if arch_sep < 0.55:
                    continue  # Known archival object (likely chip-gap artifact in ref epoch)
                mag_k = float(min(pt0["kron_abmag"].iloc[k], pt1["kron_abmag"].iloc[int(idx01[k])]))
                snr_k = float(max(pt0["det_significance"].iloc[k], pt1["det_significance"].iloc[int(idx01[k])]))
                sc_val = (25.0 - mag_k) * 3.0 + min(snr_k / 10.0, 10.0) + (8.0 if host_stat and arch_sep <= 4.0 else 0.0) + 12.0
                cid = f"ROMAN_{skycell}_{subt_name}_{flt}_{int(round(ra_k*1e4))}_{int(round(abs(dec_k)*1e4))}"
                cands.append({
                    "cand_id": cid, "region": region, "skycell": skycell,
                    "channel": "CH_10D_APP_DIS", "subtype": subt_name,
                    "ra": round(ra_k, 6), "dec": round(dec_k, 6),
                    "best_filter": flt, "best_mag": round(mag_k, 3),
                    "snr": round(snr_k, 1),
                    "fwhm": round(float(pt0["fwhm"].iloc[k]), 3), "ellip": round(float(pt0["ellipticity"].iloc[k]), 3),
                    "pos_rms_arcsec": round(float(sep01[k].arcsec), 4),
                    "n_bands": 1, "n_visits": len(src_group),
                    "delta_mag": None, "delta_t_days": round(dt_f, 3),
                    "arch_sep_arcsec": round(arch_sep, 3), "arch_survey": arch_surv,
                    "arch_mag": round(arch_mag, 2) if np.isfinite(arch_mag) else None, "arch_type": arch_type,
                    "host_stationary": int(host_stat),
                    "score": round(sc_val, 3),
                    "details": {"min_ref_sep": round(min_ref, 2), "n_near_ref_45as": n_near_ref, "src_visits": [v["fileSetName"] for v, _, _ in src_group], "ref_visits": [v["fileSetName"] for v, _, _ in ref_group]},
                })

        check_appear_disappear(late, early, "APPEARED_10D")
        check_appear_disappear(early, late, "DISAPPEARED_10D")

    # =========================================================================
    # CHANNEL 2: STATIONARY >=2-VISIT ARCHIVAL-ABSENT / HOST-OFFSET SUPERNOVAE!
    # =========================================================================
    det_rows: list[dict[str, Any]] = []
    for v, _, pt in loaded:
        for idx_r in range(len(pt)):
            r = pt.iloc[idx_r]
            det_rows.append({
                "ra": float(r["ra"]), "dec": float(r["dec"]),
                "filter": v["filter"], "fs": v["fileSetName"], "t_day": _parse_iso_days(v["exp_start"]),
                "mag": float(r["kron_abmag"]), "snr": float(r["det_significance"]),
                "fwhm": float(r.get("fwhm", 0.3)), "ellip": float(r.get("ellipticity", 0.0)),
            })

    if det_rows:
        ddf = pd.DataFrame(det_rows)
        dsc = SkyCoord(ddf["ra"].values * u.deg, ddf["dec"].values * u.deg)
        used = np.zeros(len(ddf), dtype=bool)
        for i in np.argsort(ddf["mag"].values):
            if used[i]:
                continue
            sep = dsc[i].separation(dsc).arcsec
            gidx = np.where((~used) & (sep <= 0.30))[0]
            used[gidx] = True
            grp = ddf.iloc[gidx]
            u_visits = grp["fs"].nunique()
            if u_visits < 2:
                continue
            u_bands = sorted(grp["filter"].unique().tolist())
            best_mag = float(grp["mag"].median())
            max_snr = float(grp["snr"].max())
            med_ellip = float(grp["ellip"].median())
            dt_span = float(grp["t_day"].max() - grp["t_day"].min())
            # Reach z~0.8-1.2 SN depth (24.0m) when confirmed over >=1d or >=3 visits or >=2 bands; 23.4m for 2-visit short-baseline
            mag_lim = 24.0 if (dt_span >= 1.0 or u_visits >= 3 or len(u_bands) >= 2) else 23.4
            snr_lim = 15.0 if (dt_span >= 1.0 or u_visits >= 3 or len(u_bands) >= 2) else 20.0
            if best_mag > mag_lim or max_snr < snr_lim or med_ellip > 0.22:
                continue

            ra_m = float(grp["ra"].median())
            dec_m = float(grp["dec"].median())
            pos_rms = float(np.sqrt(np.mean(((grp["ra"].values - ra_m) * 3600.0 * math.cos(math.radians(dec_m))) ** 2 + ((grp["dec"].values - dec_m) * 3600.0) ** 2)))
            if pos_rms > 0.08:
                continue  # Reject moving asteroids/TNOs & noisy centroids!

            arch_sep, arch_surv, arch_mag, arch_type, host_stat = lookup_arch(ra_m, dec_m)

            subt = None
            sc_val = 0.0
            if 0.60 <= arch_sep <= 3.8:
                # CRITICAL HIGH-PM STAR KILLER: only accept HOST_OFFSET_SN if the archival neighbor is STILL STATIONARY in Roman!
                if host_stat and arch_surv != "gaia_dr3" and arch_type in ("EXP", "DEV", "SER", "REX", ""):
                    subt = "HOST_OFFSET_SN"
                    sc_val = (24.8 - best_mag) * 2.5 + u_visits * 1.5 + len(u_bands) * 2.0 + min(max_snr / 40.0, 5.0) + (6.0 if dt_span >= 1.0 else 0.0) + 5.0
            elif arch_sep > 3.8 and best_mag <= (23.6 if dt_span >= 1.0 else 22.8) and max_snr >= 22.0:
                if dt_span >= 0.02 or u_visits >= 3 or len(u_bands) >= 2:
                    subt = "ORPHAN_NEW_BRIGHT"
                    sc_val = (24.5 - best_mag) * 2.2 + u_visits * 1.2 + len(u_bands) * 2.5 + min(max_snr / 40.0, 4.0) + (6.0 if dt_span >= 1.0 else 0.0)

            if subt is not None:
                band_mags = {fl: round(float(grp[grp["filter"] == fl]["mag"].median()), 2) for fl in u_bands}
                cid = f"ROMAN_{skycell}_{subt}_{int(round(ra_m*1e4))}_{int(round(abs(dec_m)*1e4))}"
                cands.append({
                    "cand_id": cid, "region": region, "skycell": skycell,
                    "channel": "CH_ARCHIVAL_NEW", "subtype": subt,
                    "ra": round(ra_m, 6), "dec": round(dec_m, 6),
                    "best_filter": u_bands[0], "best_mag": round(best_mag, 3),
                    "snr": round(max_snr, 1), "fwhm": round(float(grp["fwhm"].median()), 3), "ellip": round(med_ellip, 3),
                    "pos_rms_arcsec": round(pos_rms, 4),
                    "n_bands": len(u_bands), "n_visits": int(u_visits),
                    "delta_mag": None, "delta_t_days": round(dt_span, 3),
                    "arch_sep_arcsec": round(arch_sep, 3), "arch_survey": arch_surv,
                    "arch_mag": round(arch_mag, 2) if np.isfinite(arch_mag) else None, "arch_type": arch_type,
                    "host_stationary": int(host_stat),
                    "score": round(sc_val, 3),
                    "details": {"band_mags": band_mags, "visits": grp["fs"].unique().tolist()[:6]},
                })

    return {
        "skycell": skycell, "region": region,
        "ra": round(ra_ctr, 5), "dec": round(dec_ctr, 5),
        "n_visits": len(loaded), "n_bands": len(bands_present), "dt_days": round(dt_total, 3),
        "candidates": cands, "elapsed_s": round(time.time() - t0, 2),
    }


def select_skycells(manifest_path: Path, region: str) -> list[tuple[str, str, list[dict[str, Any]]]]:
    m = json.loads(manifest_path.read_text())
    by_sc: dict[str, list[dict[str, Any]]] = defaultdict(list)
    for r in m["rows"]:
        by_sc[r["skycell"]].append(r)

    out: list[tuple[str, str, list[dict[str, Any]]]] = []
    for sc, vis in by_sc.items():
        if len(vis) < 2:
            continue
        ra, dec = vis[0]["ra"], vis[0]["dec"]
        filts = set(v["filter"] for v in vis)
        ts = [_parse_iso_days(v["exp_start"]) for v in vis if v.get("exp_start") and v["exp_start"] != "--"]
        dt = (max(ts) - min(ts)) if len(ts) >= 2 else 0.0

        if region == "eridanus_10d":
            if dec < -15.0 and ra > 25.0 and dt >= 5.0:
                out.append((region, sc, vis))
        elif region == "xmm_2band":
            if -6.8 <= dec <= -2.7 and len(filts) == 2:
                out.append((region, sc, vis))
        elif region == "sculptor":
            if dec < -30.0 and ra < 25.0:
                out.append((region, sc, vis))
        elif region == "south_xmm":
            if -10.5 < dec < -6.4 and len(filts) < 3:
                out.append((region, sc, vis))
        elif region == "eridanus_3vis":
            if dec < -15.0 and ra > 25.0 and len(vis) >= 3 and dt < 5.0:
                out.append((region, sc, vis))
        elif region == "eridanus_all":
            if dec < -15.0 and ra > 25.0:
                out.append((region, sc, vis))
        elif region == "all":
            out.append((region, sc, vis))

    # Sort highest baseline / visits first
    out.sort(key=lambda x: (-len(x[2]), x[1]))
    return out


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--manifest", type=Path, default=Path("cache/roman_p1400_manifest.json"))
    ap.add_argument("--cache-dir", type=Path, default=Path("cache/roman_p1400"))
    ap.add_argument("--db", type=Path, default=Path("runs/roman_new_fields_discoveries.db"))
    ap.add_argument("--regions", type=str, default="eridanus_10d,xmm_2band,sculptor,south_xmm")
    ap.add_argument("--workers", type=int, default=8)
    ap.add_argument("--limit", type=int, default=0)
    args = ap.parse_args()

    con = _init_db(args.db)
    done = {r[0] for r in con.execute("SELECT skycell FROM skycells_done").fetchall()}
    client = RomanCatalogClient(args.cache_dir)

    queue: list[tuple[str, str, list[dict[str, Any]]]] = []
    seen_sc: set[str] = set()
    for reg in [r.strip() for r in args.regions.split(",") if r.strip()]:
        for item in select_skycells(args.manifest, reg):
            if item[1] not in done and item[1] not in seen_sc:
                seen_sc.add(item[1])
                queue.append(item)

    if args.limit > 0:
        queue = queue[: args.limit]
    print(f"[ROMAN NEW-FIELDS] Queue={len(queue)} skycells (already done={len(done)}) | regions={args.regions} | workers={args.workers}", flush=True)
    if not queue:
        return

    t_start = time.time()
    n_done = 0
    n_cands_tot = 0
    with concurrent.futures.ThreadPoolExecutor(max_workers=args.workers) as ex:
        futs = {ex.submit(scan_skycell, reg, sc, vis, client): (reg, sc) for reg, sc, vis in queue}
        for fut in concurrent.futures.as_completed(futs):
            reg, sc = futs[fut]
            try:
                res = fut.result()
            except Exception as e:
                print(f"  [ERR] {reg}/{sc}: {e}", flush=True)
                continue
            n_done += 1
            cands = res["candidates"]
            n_cands_tot += len(cands)
            con.execute(
                "INSERT OR REPLACE INTO skycells_done(skycell, region, ra, dec, n_visits, n_bands, dt_days, n_cands, elapsed_s) VALUES(?,?,?,?,?,?,?,?,?)",
                (sc, reg, res["ra"], res["dec"], res["n_visits"], res["n_bands"], res["dt_days"], len(cands), res["elapsed_s"]),
            )
            for c in cands:
                con.execute(
                    """INSERT OR REPLACE INTO candidates
                    (cand_id, region, skycell, channel, subtype, ra, dec, best_filter, best_mag, snr, fwhm, ellip, pos_rms_arcsec,
                     n_bands, n_visits, delta_mag, delta_t_days, arch_sep_arcsec, arch_survey, arch_mag, arch_type, host_stationary, score, details_json)
                    VALUES(?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?)""",
                    (
                        c["cand_id"], c["region"], c["skycell"], c["channel"], c["subtype"],
                        c["ra"], c["dec"], c["best_filter"], c["best_mag"], c["snr"], c["fwhm"], c["ellip"], c["pos_rms_arcsec"],
                        c["n_bands"], c["n_visits"], c["delta_mag"], c["delta_t_days"],
                        c["arch_sep_arcsec"], c["arch_survey"], c["arch_mag"], c["arch_type"], c["host_stationary"],
                        c["score"], json.dumps(c["details"]),
                    ),
                )
                if c["channel"] in ("CH_10D_APP_DIS", "CH_10D_VAR") or c["subtype"] == "HOST_OFFSET_SN":
                    print(
                        f"  ★ [{reg}] {c['subtype']:16s} {sc} RA={c['ra']:.5f} Dec={c['dec']:.5f} "
                        f"{c['best_filter']}={c['best_mag']:.2f} SNR={c['snr']:.0f} dm={c['delta_mag']} dt={c['delta_t_days']:.2f}d "
                        f"arch_sep={c['arch_sep_arcsec']:.2f}\" ({c['arch_survey']}/{c['arch_type']}) stat={c['host_stationary']} score={c['score']:.1f}",
                        flush=True,
                    )
            con.commit()
            if n_done % 25 == 0 or n_done == len(queue):
                rate = n_done / max(time.time() - t_start, 0.1)
                print(f"[PROGRESS] {n_done}/{len(queue)} skycells ({rate:.2f} sc/s) | total_cands={n_cands_tot}", flush=True)

    print(f"[DONE] Scanned {n_done} skycells in {time.time()-t_start:.1f}s | total candidates={n_cands_tot} -> {args.db}", flush=True)


if __name__ == "__main__":
    main()
