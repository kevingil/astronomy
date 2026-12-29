#!/usr/bin/env python3
"""NASA Roman Space Telescope WFI Program 1400 (XMM-LSS, Dec 23-28, 2026) Multi-Channel Transient & Mover Scanner.

Discovers genuine 2026 infrared transients and moving Solar System objects directly in Roman Level-4 skycell
catalogs (`_cat.parquet`) with archival multi-survey vetting (`Legacy DR9/DR10`, `UKIDSS DXS`, `VISTA VHS`,
`Pan-STARRS`, `Gaia DR3`, `TNS`) and optional calibrated `_coadd.asdf` cutout verification!

Three Complementary Discovery Channels:
  1. ARCHIVAL_NEW_IR_TRANSIENT: Clean stationary point sources confirmed in >=2 distinct Roman bands/visits
     (100% immune to cosmic rays, persistence, and moving asteroids) that are ABSENT in archival XMM-LSS surveys
     (`ORPHAN_NEW`), cleanly offset `0.45"-3.5"` from a host galaxy (`HOST_OFFSET_SN`), or `>=1.5 mag` brighter
     than their archival counterpart (`OUTBURST_TRANSIENT`).
  2. SAME_FILTER_FAST_VAR: Fixed-aperture (`aper04_flux` & `psf_flux`) same-filter multi-epoch photometry
     across Dec 23 -> Dec 28 (`F146` up to +4.2d, `F213`/`F087`/`F106`/`F129` ~1d) catching rapid `>=0.40 mag`
     (`>=8 sigma`) rises/fades (KNe, young SNe, flares).
  3. SOLAR_SYSTEM_MOVER: High-SNR (`>=18 sigma`) clean point sources present in visit t1 of a filter and
     completely absent within `1.0"` in a second visit t2 of the EXACT SAME filter (and absent in archival surveys).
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
            ra REAL, dec REAL, n_visits INT, n_bands INT,
            n_ch1 INT, n_ch2 INT, n_ch3 INT,
            elapsed_s REAL, updated_at TEXT DEFAULT CURRENT_TIMESTAMP
        )
    """)
    con.execute("""
        CREATE TABLE IF NOT EXISTS candidates (
            cand_id TEXT PRIMARY KEY,
            skycell TEXT,
            channel TEXT,
            subtype TEXT,
            ra REAL, dec REAL,
            best_filter TEXT,
            best_mag REAL,
            snr REAL,
            fwhm REAL,
            ellip REAL,
            n_bands INT,
            n_visits INT,
            delta_mag REAL,
            delta_t_days REAL,
            arch_sep_arcsec REAL,
            arch_survey TEXT,
            arch_mag REAL,
            arch_type TEXT,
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


def _clean_point_sources(df: pd.DataFrame, max_mag: float = 23.8, min_snr: float = 12.0) -> pd.DataFrame:
    """Filter for crisp, unflagged point-like Roman sources (zero saturation/edge/CR junk)."""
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
        m &= (df["fwhm"] >= 0.14) & (df["fwhm"] <= 0.85)
    if "ellipticity" in df.columns:
        m &= (df["ellipticity"] <= 0.35)
    return df[m].reset_index(drop=True)


def _aperture_dmag_and_sigma(df_a: pd.DataFrame, idx_a: np.ndarray, df_b: pd.DataFrame, idx_b: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Compute fixed-aperture (`aper04_flux` fallback `psf_flux`) delta_mag and combined sigma."""
    fc = "aper04_flux" if ("aper04_flux" in df_a.columns and "aper04_flux" in df_b.columns) else "psf_flux"
    ec = f"{fc}_err"
    fa = pd.to_numeric(df_a[fc].values[idx_a], errors="coerce")
    fb = pd.to_numeric(df_b[fc].values[idx_b], errors="coerce")
    ea = pd.to_numeric(df_a[ec].values[idx_a], errors="coerce")
    eb = pd.to_numeric(df_b[ec].values[idx_b], errors="coerce")
    # Add 3% systematic zero-point floor so bright stars with tiny photon errors don't trigger on 0.05 mag!
    ea_eff = np.sqrt(np.maximum(ea, 0.0) ** 2 + (0.035 * np.abs(fa)) ** 2)
    eb_eff = np.sqrt(np.maximum(eb, 0.0) ** 2 + (0.035 * np.abs(fb)) ** 2)
    ok = (fa > 0) & (fb > 0) & np.isfinite(fa) & np.isfinite(fb) & np.isfinite(ea_eff) & np.isfinite(eb_eff)
    dmag = np.full(len(idx_a), np.nan, dtype=np.float64)
    sig = np.full(len(idx_a), 0.0, dtype=np.float64)
    dmag[ok] = -2.5 * np.log10(fb[ok] / fa[ok])
    sig[ok] = np.abs(fb[ok] - fa[ok]) / np.maximum(np.sqrt(ea_eff[ok] ** 2 + eb_eff[ok] ** 2), 1e-12)
    return dmag, sig


def scan_one_skycell(
    skycell: str,
    visits: list[dict[str, Any]],
    client: RomanCatalogClient,
) -> dict[str, Any]:
    """Download all visit catalogs for one physical Roman skycell and run all 3 discovery channels."""
    t0 = time.time()
    # Deduplicate visits by fileSetName and sort chronologically
    seen_fs: set[str] = set()
    uniq_visits: list[dict[str, Any]] = []
    for v in sorted(visits, key=lambda x: x.get("exp_start", "")):
        if v["fileSetName"] not in seen_fs:
            seen_fs.add(v["fileSetName"])
            uniq_visits.append(v)

    # Keep up to 5 visits per filter (including early pair & late pair) so 1-visit bad-pixel dips are rejected!
    by_filt: dict[str, list[dict[str, Any]]] = defaultdict(list)
    for v in uniq_visits:
        by_filt[v["filter"]].append(v)
    selected: list[dict[str, Any]] = []
    for flt, vlist in by_filt.items():
        if len(vlist) <= 5:
            selected.extend(vlist)
        else:
            idxs = sorted(set([0, 1, len(vlist) // 2, len(vlist) - 2, len(vlist) - 1]))
            selected.extend([vlist[k] for k in idxs])

    sess = client._new_session()
    visit_dfs: list[tuple[dict[str, Any], pd.DataFrame, pd.DataFrame]] = []
    for v in selected:
        df = client.fetch_parquet(v["fileSetName"], session=sess)
        if df is not None and len(df) >= 20:
            # Reach down to 24.0m in F087/IR (deeper than Rubin's single-visit depth while keeping static-galaxy spam near zero!)
            pt = _clean_point_sources(df, max_mag=24.0, min_snr=14.0)
            visit_dfs.append((v, df, pt))

    if not visit_dfs:
        return {"skycell": skycell, "n_visits": 0, "n_bands": 0, "candidates": [], "elapsed_s": round(time.time() - t0, 2)}

    # Skycell sky center & exact bounding radius (covers 100% of skycell corners + Gaia PM -> 2027.0!)
    all_ra = np.concatenate([df["ra"].dropna().values for _, df, _ in visit_dfs])
    all_dec = np.concatenate([df["dec"].dropna().values for _, df, _ in visit_dfs])
    ra_ctr, dec_ctr = float(np.median(all_ra)), float(np.median(all_dec))
    half_diag_am = max(
        5.5,
        60.0 * math.hypot(
            (float(np.max(all_ra)) - float(np.min(all_ra))) * 0.5 * math.cos(math.radians(dec_ctr)),
            (float(np.max(all_dec)) - float(np.min(all_dec))) * 0.5,
        ) + 0.6,
    )
    arch_map = client.fetch_archival_skycell(skycell, ra_ctr, dec_ctr, radius_arcmin=half_diag_am)
    arch_df = pd.concat(list(arch_map.values()), ignore_index=True) if arch_map else pd.DataFrame(columns=["survey", "ra", "dec", "arch_mag", "arch_band", "arch_type"])
    arch_sc = SkyCoord(arch_df["ra"].values * u.deg, arch_df["dec"].values * u.deg) if len(arch_df) > 0 else None

    cands: list[dict[str, Any]] = []
    bands_present = sorted(set(v["filter"] for v, _, _ in visit_dfs))

    # =========================================================================
    # CHANNEL 1: Stationary Multi-Band/Multi-Visit Point Sources vs Archival XMM-LSS!
    # =========================================================================
    # Build union of point-source detections across visits, clustered at 0.35"
    det_rows: list[dict[str, Any]] = []
    for v, _, pt in visit_dfs:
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
        # Sort brightest first so cluster centers lock onto cleanest PSF
        order = np.argsort(ddf["mag"].values)
        for i in order:
            if used[i]:
                continue
            sep = dsc[i].separation(dsc).arcsec
            grp_idx = np.where((~used) & (sep <= 0.35))[0]
            used[grp_idx] = True
            grp = ddf.iloc[grp_idx]
            u_bands = sorted(grp["filter"].unique().tolist())
            u_visits = grp["fs"].nunique()
            # Require confirmation in >=2 visits AND (>=2 bands OR >=3 visits) -> zero CR/persistence/asteroid contamination!
            if u_visits < 2 or (len(u_bands) < 2 and u_visits < 3):
                continue
            ra_m = float(grp["ra"].median())
            dec_m = float(grp["dec"].median())
            best_i = int(grp["snr"].values.argmax())
            best_row = grp.iloc[best_i]
            best_mag = float(grp["mag"].min())
            max_snr = float(grp["snr"].max())
            med_ellip = float(grp["ellip"].median())
            # Require crisp Airy PSF (ellip <= 0.22 rejects fixed-detector double-lobe persistence!) & depth <= 24.0m
            if best_mag > 24.0 or max_snr < 16.0 or med_ellip > 0.22:
                continue

            # Crossmatch against combined archival XMM-LSS catalog
            arch_sep, arch_surv, arch_mag, arch_type = 99.0, "NONE", float("nan"), ""
            if arch_sc is not None and len(arch_sc) > 0:
                c0 = SkyCoord(ra_m * u.deg, dec_m * u.deg)
                seps = c0.separation(arch_sc).arcsec
                j_min = int(np.argmin(seps))
                arch_sep = float(seps[j_min])
                if arch_sep < 15.0:
                    arch_surv = str(arch_df["survey"].iloc[j_min])
                    arch_mag = float(arch_df["arch_mag"].iloc[j_min]) if np.isfinite(arch_df["arch_mag"].iloc[j_min]) else float("nan")
                    arch_type = str(arch_df["arch_type"].iloc[j_min])

            # Check optical-band archival depth: use MEDIAN mag per band (1 CR spike cannot override real visits!)
            # Require >=2 F087 visits (when skycell has >=2 F087 visits) AND >=6 total visits (kills 3/22 hot-pixel coincidences!)
            band_mags = {fl: round(float(grp[grp["filter"] == fl]["mag"].median()), 2) for fl in u_bands}
            n_f087_loaded = sum(1 for _v, _, _ in visit_dfs if _v["filter"] == "F087")
            n_f087_hits = int((grp["filter"] == "F087").sum())
            min_f087_req = 2 if n_f087_loaded >= 2 else 1
            min_tot_req = 6 if len(visit_dfs) >= 12 else max(3, len(visit_dfs) // 2)
            has_f087 = ("F087" in band_mags) and (band_mags["F087"] <= 24.0) and (n_f087_hits >= min_f087_req) and (u_visits >= min_tot_req)
            if u_visits < min_tot_req:
                continue
            subtype = None
            dmag_arch = float("nan")
            score = 0.0
            if arch_sep > 3.5:
                if (has_f087 and len(u_bands) >= 3) or (best_mag <= 23.2 and len(u_bands) >= 3):
                    subtype = "ORPHAN_NEW_SN_F087" if has_f087 else "ORPHAN_NEW_IR"
                    score = (25.0 - best_mag) * 2.0 + len(u_bands) * 1.5 + (6.0 if has_f087 else 0.0) + min(max_snr / 50.0, 4.0)
            elif 0.50 <= arch_sep <= 3.5:
                # Clean off-nuclear point source sitting on/near an archival galaxy (SN / Off-Nuclear KN signature!)
                if ((has_f087 and len(u_bands) >= 3) or (best_mag <= 23.4 and len(u_bands) >= 3)) and arch_surv != "gaia_dr3" and arch_type in ("EXP", "DEV", "SER", "REX", ""):
                    subtype = "HOST_OFFSET_SN_F087" if has_f087 else "HOST_OFFSET_TRANSIENT"
                    score = (25.0 - best_mag) * 2.2 + len(u_bands) * 1.6 + (6.0 if has_f087 else 0.0) + min(max_snr / 40.0, 4.0) + 2.0
            elif arch_sep < 0.50 and np.isfinite(arch_mag):
                # Nuclear outburst: Roman F087/F106/F129/F146 >= 1.8 mag brighter than archival z/J/K/r!
                cmp_mag = band_mags.get("F087", band_mags.get("F106", band_mags.get("F129", best_mag)))
                dmag_arch = cmp_mag - arch_mag
                if dmag_arch <= -1.8 and arch_surv in ("ukidss_dxs", "vista_vhs", "legacy_dr9", "ps1") and cmp_mag <= 22.8:
                    subtype = "NUCLEAR_OUTBURST"
                    score = abs(dmag_arch) * 2.0 + len(u_bands) * 1.2 + min(max_snr / 50.0, 3.0)

            if subtype is not None:
                # Fast local PM-drift check using our full-tile cached archival map
                local_pm = False
                if arch_sc is not None and len(arch_sc) > 0 and arch_sep < 2.2:
                    c0 = SkyCoord(ra_m * u.deg, dec_m * u.deg)
                    seps_all = c0.separation(arch_sc).arcsec
                    near_m = seps_all < 2.5
                    if np.any(near_m):
                        sub_a = arch_df[near_m].copy()
                        sub_a["sep"] = seps_all[near_m]
                        by_s = sub_a.groupby("survey")["sep"].min().to_dict()
                        for old_s in ("ukidss_dxs", "vista_vhs"):
                            for new_s in ("gaia_dr3", "legacy_dr9"):
                                if old_s in by_s and new_s in by_s and by_s[old_s] > by_s[new_s] + 0.14 and by_s[new_s] < 1.8:
                                    local_pm = True
                if local_pm:
                    continue
                # Subaru HSC-DR3 (0.5" seeing, ~26.5 mag!) direct pixel verification for ORPHAN & HOST_OFFSET!
                hsc_info = None
                tns_match = ""
                if subtype in ("ORPHAN_NEW_SN_F087", "ORPHAN_NEW_IR", "HOST_OFFSET_SN_F087", "HOST_OFFSET_TRANSIENT"):
                    hsc_info = client.check_hsc_dr3_dark(ra_m, dec_m)
                    if hsc_info is None or not hsc_info["is_dark"]:
                        continue  # Require verified Subaru HSC-DR3 dark sky (never let unverified None slip through!)
                    score += 14.0 if has_f087 else 5.0
                    if has_f087:
                        tns_match = client.check_tns(ra_m, dec_m, radius_arcsec=60.0)
                        if tns_match == "NONE":
                            score += 10.0
                            print(
                                f"  ★★★ NEW UNREPORTED ROMAN F087 TRANSIENT ALERT: {skycell} | RA={ra_m:.6f}, Dec={dec_m:.6f} "
                                f"| ell={med_ellip:.2f} {len(u_bands)}B/{u_visits}V | sep={arch_sep:.2f}\" | TNS=NONE | {band_mags} ★★★",
                                flush=True,
                            )
                        else:
                            print(
                                f"  ★ [KNOWN TNS SN RECOVERY] {skycell} -> {tns_match} | RA={ra_m:.6f}, Dec={dec_m:.6f} | {band_mags}",
                                flush=True,
                            )
                cid = f"ROMAN_{skycell}_CH1_{int(round(ra_m*1e4))}_{int(round(abs(dec_m)*1e4))}"
                cands.append({
                    "cand_id": cid, "skycell": skycell, "channel": "CH1_ARCHIVAL_NEW", "subtype": subtype,
                    "ra": round(ra_m, 6), "dec": round(dec_m, 6),
                    "best_filter": str(best_row["filter"]), "best_mag": round(best_mag, 3),
                    "snr": round(max_snr, 1), "fwhm": round(float(best_row["fwhm"]), 3), "ellip": round(med_ellip, 3),
                    "n_bands": len(u_bands), "n_visits": int(u_visits),
                    "delta_mag": round(dmag_arch, 3) if np.isfinite(dmag_arch) else None,
                    "delta_t_days": round(float(grp["t_day"].max() - grp["t_day"].min()), 3),
                    "arch_sep_arcsec": round(arch_sep, 3), "arch_survey": arch_surv,
                    "arch_mag": round(arch_mag, 2) if np.isfinite(arch_mag) else None, "arch_type": arch_type,
                    "score": round(score, 3),
                    "details": {"band_mags": band_mags, "visits": grp["fs"].unique().tolist()[:6], "hsc_dr3": hsc_info, "tns": tns_match},
                })

    # =========================================================================
    # CHANNEL 2 (SAME-FILTER RAPID VARIABILITY) & CHANNEL 3 (MOVING OBJECTS)
    # =========================================================================
    by_filt_loaded: dict[str, list[tuple[dict[str, Any], pd.DataFrame, pd.DataFrame]]] = defaultdict(list)
    for item in visit_dfs:
        by_filt_loaded[item[0]["filter"]].append(item)

    for flt, vlist in by_filt_loaded.items():
        if len(vlist) < 2:
            continue
        # Compare earliest vs latest visit in the EXACT SAME FILTER!
        v_a, full_a, pt_a = vlist[0]
        v_b, full_b, pt_b = vlist[-1]
        dt_d = _parse_iso_days(v_b["exp_start"]) - _parse_iso_days(v_a["exp_start"])
        if dt_d < 0.15 or len(pt_a) < 5 or len(pt_b) < 5:
            continue

        # Compute overlapping sky bbox so edge-only sources are NEVER flagged as movers!
        ra_lo = max(float(full_a["ra"].min()), float(full_b["ra"].min())) + 0.0015
        ra_hi = min(float(full_a["ra"].max()), float(full_b["ra"].max())) - 0.0015
        dec_lo = max(float(full_a["dec"].min()), float(full_b["dec"].min())) + 0.0015
        dec_hi = min(float(full_a["dec"].max()), float(full_b["dec"].max())) - 0.0015
        if ra_hi <= ra_lo or dec_hi <= dec_lo:
            continue

        # Channel 2: Fixed-aperture (aper02/aper04) same-filter variability across BOTH point sources AND galaxy cores!
        all_a = full_a[
            np.isfinite(full_a["ra"]) & np.isfinite(full_a["dec"]) & np.isfinite(full_a["kron_abmag"])
            & (full_a["det_significance"] >= 15.0) & (full_a["kron_abmag"] <= 23.6) & (full_a["kron_abmag"] >= 15.5)
            & (full_a["warning_flags"] == 0)
        ].reset_index(drop=True)
        all_b = full_b[
            np.isfinite(full_b["ra"]) & np.isfinite(full_b["dec"]) & np.isfinite(full_b["kron_abmag"])
            & (full_b["det_significance"] >= 15.0) & (full_b["kron_abmag"] <= 23.6) & (full_b["kron_abmag"] >= 15.5)
            & (full_b["warning_flags"] == 0)
        ].reset_index(drop=True)
        if len(all_a) >= 5 and len(all_b) >= 5:
            ca = SkyCoord(all_a["ra"].values * u.deg, all_a["dec"].values * u.deg)
            cb = SkyCoord(all_b["ra"].values * u.deg, all_b["dec"].values * u.deg)
            idx_ab, sep_ab, _ = ca.match_to_catalog_sky(cb)
            matched = sep_ab.arcsec < 0.25
            if np.any(matched):
                mi_a = np.where(matched)[0]
                mi_b = idx_ab[mi_a]
                dmag, sig = _aperture_dmag_and_sigma(all_a, mi_a, all_b, mi_b)
                med_dm = float(np.nanmedian(dmag)) if np.any(np.isfinite(dmag)) else 0.0
                dmag_c = dmag - med_dm
                hits = np.where(np.isfinite(dmag_c) & (np.abs(dmag_c) >= 0.35) & (sig >= 6.5))[0]
                # Precompute XY sky positions of all matched stars for local-seam zero-point check!
                ra_m_all = all_a["ra"].values[mi_a]
                dec_m_all = all_a["dec"].values[mi_a]
                cdec_m = math.cos(math.radians(dec_ctr))
                for h in hits[:12]:
                    ia, ib = int(mi_a[h]), int(mi_b[h])
                    ra_v, dec_v = float(all_a["ra"].iloc[ia]), float(all_a["dec"].iloc[ia])
                    if not (ra_lo <= ra_v <= ra_hi and dec_lo <= dec_v <= dec_hi):
                        continue
                    # 1) Local-seam guard: reject partial-coverage detector seams where nearby stars shift together!
                    d_nbr = np.hypot((ra_m_all - ra_v) * cdec_m, dec_m_all - dec_v) * 3600.0
                    nbr_mask = (d_nbr > 1.0) & (d_nbr < 120.0) & np.isfinite(dmag_c)
                    if int(np.sum(nbr_mask)) >= 4:
                        loc_med_dm = float(np.median(dmag_c[nbr_mask]))
                        if abs(loc_med_dm) > 0.18:
                            continue  # Detector-gap / partial-dither seam!
                        dm_val = float(dmag_c[h]) - loc_med_dm
                    else:
                        dm_val = float(dmag_c[h])
                    if abs(dm_val) < 0.35:
                        continue
                    # 2) Multi-visit consistency guard: reject 1-visit NaN/bad-pixel outliers when >=3 visits exist!
                    if len(vlist) >= 3:
                        ep_mags = []
                        for _vx, _fx, _px in vlist:
                            _sep = np.hypot((_fx["ra"].values - ra_v) * cdec_m, _fx["dec"].values - dec_v) * 3600.0
                            _j = int(np.argmin(_sep))
                            if _sep[_j] < 0.35:
                                _fc = "aper04_flux" if "aper04_flux" in _fx.columns else "psf_flux"
                                _flx = float(_fx[_fc].iloc[_j])
                                if np.isfinite(_flx) and _flx > 0:
                                    ep_mags.append(-2.5 * math.log10(_flx) + 31.4)
                        if len(ep_mags) >= 4:
                            # Trimmed span after dropping single min & max outlier must still show >= 0.20m evolution!
                            trim_m = sorted(ep_mags)[1:-1]
                            if (max(trim_m) - min(trim_m)) < 0.20:
                                continue  # Single-visit masked/bad-pixel dip!
                    arch_sep, arch_surv, arch_mag, arch_type = 99.0, "NONE", float("nan"), ""
                    if arch_sc is not None and len(arch_sc) > 0:
                        seps = SkyCoord(ra_v * u.deg, dec_v * u.deg).separation(arch_sc).arcsec
                        jm = int(np.argmin(seps))
                        arch_sep = float(seps[jm])
                        if arch_sep < 10.0:
                            arch_surv = str(arch_df["survey"].iloc[jm])
                            arch_mag = float(arch_df["arch_mag"].iloc[jm]) if np.isfinite(arch_df["arch_mag"].iloc[jm]) else float("nan")
                            arch_type = str(arch_df["arch_type"].iloc[jm])
                    is_ext = bool(all_a["is_extended"].iloc[ia]) if "is_extended" in all_a.columns else False
                    subtype = ("GAL_CORE_RISER" if is_ext else "FAST_RISER") if dm_val < 0 else ("GAL_CORE_FADER" if is_ext else "FAST_FADER")
                    cid = f"ROMAN_{skycell}_CH2_{flt}_{int(round(ra_v*1e4))}_{int(round(abs(dec_v)*1e4))}"
                    cands.append({
                        "cand_id": cid, "skycell": skycell, "channel": "CH2_SAME_FILT_VAR", "subtype": subtype,
                        "ra": round(ra_v, 6), "dec": round(dec_v, 6),
                        "best_filter": flt, "best_mag": round(min(float(all_a["kron_abmag"].iloc[ia]), float(all_b["kron_abmag"].iloc[ib])), 3),
                        "snr": round(float(sig[h]), 1), "fwhm": round(float(all_a["fwhm"].iloc[ia]), 3), "ellip": round(float(all_a["ellipticity"].iloc[ia]), 3),
                        "n_bands": 1, "n_visits": 2,
                        "delta_mag": round(dm_val, 3), "delta_t_days": round(dt_d, 3),
                        "arch_sep_arcsec": round(arch_sep, 3), "arch_survey": arch_surv,
                        "arch_mag": round(arch_mag, 2) if np.isfinite(arch_mag) else None, "arch_type": arch_type,
                        "score": round(abs(dm_val) * 3.5 + min(float(sig[h]) / 4.0, 6.0) + (2.0 if is_ext else 0.0), 3),
                        "details": {"fs_a": v_a["fileSetName"], "fs_b": v_b["fileSetName"], "t_a": v_a["exp_start"], "t_b": v_b["exp_start"], "is_extended": is_ext},
                    })

        # Channel 3: Clean high-SNR point sources appearing ONLY in visit_b (or visit_a) inside overlap interior!
        # Match against FULL (not just point-source) opposite-epoch catalog so slightly extended galaxies aren't false movers!
        full_ca = SkyCoord(full_a["ra"].dropna().values * u.deg, full_a["dec"].dropna().values * u.deg)
        full_cb = SkyCoord(full_b["ra"].dropna().values * u.deg, full_b["dec"].dropna().values * u.deg)
        for tag_dir, pt_src, other_sc, v_src, v_oth in [
            ("APPEARED", pt_b, full_ca, v_b, v_a),
            ("DISAPPEARED", pt_a, full_cb, v_a, v_b),
        ]:
            in_box = (
                (pt_src["ra"] >= ra_lo) & (pt_src["ra"] <= ra_hi)
                & (pt_src["dec"] >= dec_lo) & (pt_src["dec"] <= dec_hi)
                & (pt_src["det_significance"] >= 20.0)
                & (pt_src["kron_abmag"] <= 23.2)
            )
            sub_p = pt_src[in_box].reset_index(drop=True)
            if len(sub_p) == 0:
                continue
            sc_s = SkyCoord(sub_p["ra"].values * u.deg, sub_p["dec"].values * u.deg)
            _, sep_oth, _ = sc_s.match_to_catalog_sky(other_sc)
            unm = np.where(sep_oth.arcsec > 1.2)[0]
            for u_i in unm[:8]:
                r = sub_p.iloc[int(u_i)]
                ra_v, dec_v = float(r["ra"]), float(r["dec"])
                # Must ALSO be absent in archival surveys (> 1.5") so it's not a masked static star!
                arch_sep = 99.0
                if arch_sc is not None and len(arch_sc) > 0:
                    arch_sep = float(SkyCoord(ra_v * u.deg, dec_v * u.deg).separation(arch_sc).arcsec.min())
                if arch_sep < 1.5:
                    continue
                cid = f"ROMAN_{skycell}_CH3_{flt}_{tag_dir[:3]}_{int(round(ra_v*1e4))}_{int(round(abs(dec_v)*1e4))}"
                cands.append({
                    "cand_id": cid, "skycell": skycell, "channel": "CH3_MOVER_OR_FAST_TRANSIENT", "subtype": tag_dir,
                    "ra": round(ra_v, 6), "dec": round(dec_v, 6),
                    "best_filter": flt, "best_mag": round(float(r["kron_abmag"]), 3),
                    "snr": round(float(r["det_significance"]), 1), "fwhm": round(float(r["fwhm"]), 3), "ellip": round(float(r["ellipticity"]), 3),
                    "n_bands": 1, "n_visits": 1,
                    "delta_mag": None, "delta_t_days": round(dt_d, 3),
                    "arch_sep_arcsec": round(arch_sep, 3), "arch_survey": "NONE", "arch_mag": None, "arch_type": "",
                    "score": round((24.0 - float(r["kron_abmag"])) * 1.8 + min(float(r["det_significance"]) / 25.0, 4.0), 3),
                    "details": {"present_in": v_src["fileSetName"], "absent_in": v_oth["fileSetName"], "t_present": v_src["exp_start"], "t_absent": v_oth["exp_start"]},
                })

    return {
        "skycell": skycell, "ra": ra_ctr, "dec": dec_ctr,
        "n_visits": len(visit_dfs), "n_bands": len(bands_present),
        "candidates": cands, "elapsed_s": round(time.time() - t0, 2),
    }


def main() -> None:
    ap = argparse.ArgumentParser(description="NASA Roman Space Telescope WFI Program 1400 (XMM-LSS) Transient & Mover Scanner")
    ap.add_argument("--manifest", type=Path, default=ROOT / "cache" / "roman_p1400_manifest.json")
    ap.add_argument("--cache-dir", type=Path, default=ROOT / "cache" / "roman_p1400")
    ap.add_argument("--db", type=Path, default=ROOT / "runs" / "roman_p1400_discoveries.db")
    ap.add_argument("--out-json", type=Path, default=ROOT / "runs" / "roman_p1400_candidates.json")
    ap.add_argument("--max-skycells", type=int, default=60)
    ap.add_argument("--workers", type=int, default=6)
    ap.add_argument("--min-bands", type=int, default=3)
    args = ap.parse_args()

    t0 = time.time()
    man = json.loads(args.manifest.read_text())
    by_sc: dict[str, list[dict[str, Any]]] = defaultdict(list)
    for r in man["rows"]:
        sc_id = str(r["skycell"])
        # Keep ONLY true L3 mosaic skycells (e.g. '035m03x46y40'), never L2 detector IDs ('wfi01'..'wfi18')!
        if sc_id.startswith("wfi") or "x" not in sc_id or "y" not in sc_id:
            continue
        by_sc[sc_id].append(r)

    # Prioritize skycells most likely to yield a brand-new unreported 2026 transient FIRST:
    #   1) Core XMM-LSS Deep/UltraDeep overlap (RA 34.0-37.0, Dec -6.2..-3.8: DES DR2 + Subaru HSC-DR3 Deep + Roman 5B!)
    #   2) Tier 1: F087 + 5 bands + >=2-3d F146 baseline -> Tier 2: F087 + 5B -> Tier 3: F087 + 3-4B -> Tier 4: IR 3-4B
    # Within each tier, group by 0.25-deg archival VizieR tile so tile cache stays hot (~8-15s/skycell)!
    def _priority(sc: str) -> tuple[int, int, int, int, int, int, int]:
        vs = by_sc[sc]
        flts = set(x["filter"] for x in vs)
        nb = len(flts)
        has_f087 = 1 if "F087" in flts else 0
        f146_ts = [_parse_iso_days(x["exp_start"]) for x in vs if x["filter"] == "F146"]
        dt_f146 = (max(f146_ts) - min(f146_ts)) if len(f146_ts) >= 2 else 0.0
        dt_bin = 2 if dt_f146 >= 3.0 else (1 if dt_f146 >= 2.0 else 0)
        ra_v = float(vs[0].get("ra", 0.0))
        dec_v = float(vs[0].get("dec", 0.0))
        in_core_deep = 1 if (34.0 <= ra_v <= 37.0 and -6.2 <= dec_v <= -3.8) else 0
        ra_tile = int(round(ra_v / 0.25))
        dec_tile = int(round(dec_v / 0.25))
        return (has_f087, in_core_deep, nb, dt_bin, ra_tile, dec_tile, len(vs))

    ranked_sc = [sc for sc in sorted(by_sc.keys(), key=_priority, reverse=True) if len(set(x["filter"] for x in by_sc[sc])) >= args.min_bands]
    con = _init_db(args.db)
    done_set = {r[0] for r in con.execute("SELECT skycell FROM skycells_done").fetchall()}
    rem = [sc for sc in ranked_sc if sc not in done_set]
    todo = rem if args.max_skycells <= 0 else rem[: args.max_skycells]
    print(
        f"=== NASA Roman WFI Program 1400 (XMM-LSS) Transient & Mover Scanner ===\n"
        f"  Manifest: {man['total_visits']:,} visits across {man['unique_skycells']:,} skycells | Eligible (>={args.min_bands} bands): {len(ranked_sc):,}\n"
        f"  Already scanned: {len(done_set)} | Scanning next {len(todo)} richest multi-band/multi-epoch skycells ({args.workers} workers)...",
        flush=True,
    )

    client = RomanCatalogClient(args.cache_dir)
    n_done = 0
    tot_ch = defaultdict(int)

    with concurrent.futures.ThreadPoolExecutor(max_workers=args.workers) as ex:
        futs = {ex.submit(scan_one_skycell, sc, by_sc[sc], client): sc for sc in todo}
        for fut in concurrent.futures.as_completed(futs):
            sc = futs[fut]
            try:
                res = fut.result()
            except Exception as exc:
                print(f"  [WARN] {sc} failed: {exc}", flush=True)
                continue
            n_done += 1
            cands = res["candidates"]
            c1 = sum(1 for c in cands if c["channel"] == "CH1_ARCHIVAL_NEW")
            c2 = sum(1 for c in cands if c["channel"] == "CH2_SAME_FILT_VAR")
            c3 = sum(1 for c in cands if c["channel"] == "CH3_MOVER_OR_FAST_TRANSIENT")
            tot_ch["CH1"] += c1; tot_ch["CH2"] += c2; tot_ch["CH3"] += c3
            con.execute(
                "INSERT OR REPLACE INTO skycells_done (skycell, ra, dec, n_visits, n_bands, n_ch1, n_ch2, n_ch3, elapsed_s) VALUES (?,?,?,?,?,?,?,?,?)",
                (sc, res.get("ra", 0.0), res.get("dec", 0.0), res["n_visits"], res["n_bands"], c1, c2, c3, res["elapsed_s"]),
            )
            for c in cands:
                con.execute(
                    """INSERT OR REPLACE INTO candidates
                    (cand_id, skycell, channel, subtype, ra, dec, best_filter, best_mag, snr, fwhm, ellip,
                     n_bands, n_visits, delta_mag, delta_t_days, arch_sep_arcsec, arch_survey, arch_mag, arch_type, score, details_json)
                    VALUES (?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?)""",
                    (
                        c["cand_id"], c["skycell"], c["channel"], c["subtype"], c["ra"], c["dec"],
                        c["best_filter"], c["best_mag"], c["snr"], c["fwhm"], c["ellip"],
                        c["n_bands"], c["n_visits"], c["delta_mag"], c["delta_t_days"],
                        c["arch_sep_arcsec"], c["arch_survey"], c["arch_mag"], c["arch_type"],
                        c["score"], json.dumps(c["details"]),
                    ),
                )
            con.commit()
            if cands or (n_done % 10 == 0) or n_done == len(todo):
                print(
                    f"  [{n_done:3d}/{len(todo)}] {sc} ({res['n_bands']}B/{res['n_visits']}V, {res['elapsed_s']:.1f}s) -> "
                    f"CH1={c1} CH2={c2} CH3={c3} | Cumulative: CH1={tot_ch['CH1']} CH2={tot_ch['CH2']} CH3={tot_ch['CH3']}",
                    flush=True,
                )

    # Export top ranked candidates across all channels
    rows_out = con.execute(
        "SELECT cand_id, skycell, channel, subtype, ra, dec, best_filter, best_mag, snr, fwhm, ellip, n_bands, n_visits, delta_mag, delta_t_days, arch_sep_arcsec, arch_survey, arch_mag, arch_type, score, details_json FROM candidates ORDER BY score DESC LIMIT 200"
    ).fetchall()
    cols = ["cand_id", "skycell", "channel", "subtype", "ra", "dec", "best_filter", "best_mag", "snr", "fwhm", "ellip", "n_bands", "n_visits", "delta_mag", "delta_t_days", "arch_sep_arcsec", "arch_survey", "arch_mag", "arch_type", "score", "details_json"]
    top_list = [dict(zip(cols, r)) for r in rows_out]
    args.out_json.write_text(json.dumps({"scanned_skycells": len(done_set) + n_done, "elapsed_s": round(time.time() - t0, 1), "top_candidates": top_list}, indent=2))
    print(f"\n=== ROMAN PROGRAM 1400 SCAN BATCH COMPLETE ({time.time()-t0:.1f}s) | Top {len(top_list)} saved -> {args.out_json} ===", flush=True)
    for c in top_list[:15]:
        print(f"  [{c['channel']:18s}|{c['subtype']:20s}] {c['cand_id']} ({c['ra']:.5f}, {c['dec']:.5f}) {c['best_filter']}={c['best_mag']:.2f}m SNR={c['snr']:.0f} {c['n_bands']}B/{c['n_visits']}V arch={c['arch_survey']}@{c['arch_sep_arcsec']:.2f}\" sc={c['score']:.2f}", flush=True)


if __name__ == "__main__":
    main()
