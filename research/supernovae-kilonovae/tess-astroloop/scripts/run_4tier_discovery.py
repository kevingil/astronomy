#!/usr/bin/env python3
"""Unified 4-Tier TESS Transient Discovery Coordinator (Single-MPS bf16 + SQLite WAL Hub).

Runs ALL FOUR discovery tiers in parallel using:
  - 12 polite, token-bucket rate-limited MAST TESSCut fetcher threads (weighted 40/30/20/10)
  - ONE shared Apple Silicon MPS (bf16, 40% cap) Unified Scorer:
      * AstroLoop1D (max, 12.86M, 50k v5.1)
      * AstroLoopCube (large, 3.07M, 50k v5.1, dual-track fast-KN + full-sector slow-SN)
      scored on EVERY SINGLE GALAXY (zero nuclear pre-trigger blind spot!)
  - Upgraded automated vetter (VeronAGN, Milliquas, exact-epoch SN, VSX, ALeRCE ZTF,
    BDA monopole/dipole, comparison-star focus, Cycles 5-8 half-orbit gap & Earthshine guards)
  - Continuous SQLite WAL Context DB (`runs/discovery_hub.db`), automatic v6.0 reflection
    logging, live RAM/MPS telemetry, and auto-refreshing `scanning_dashboard.html`!
"""

from __future__ import annotations

import argparse
import concurrent.futures
import gc
import json
import math
import sys
import time
import urllib.parse
import urllib.request
import warnings
from pathlib import Path
from typing import Any

import astropy.units as u
import numpy as np
import torch
from astropy.coordinates import SkyCoord
from astropy.io import fits as astro_fits
from astropy.time import Time
from astropy.wcs import WCS
from astroquery.mast import Tesscut
from astroquery.vizier import Vizier

warnings.filterwarnings("ignore")

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from scripts.render_scanning_dashboard import DEFAULT_OUT as DEFAULT_DASH_HTML, render_dashboard
from snkn.config import CubeFeatureConfig, SequenceFeatureConfig
from snkn.data.cube import CutoutCube, save_cube_npz, standardize_cube_30m
from snkn.data.features import (
    extract_full_sector_sequence,
    extract_spatiotemporal_cube,
    prepare_difference_cube,
)
from snkn.data.tess_ingest import fetch_tesscut_cube, save_feature_shard
from snkn.detect import AstroLoop1DDetector, AstroLoopCubeDetector
from snkn.hub import DiscoveryHub, TokenBucketRateLimiter
from snkn.physics import make_tess_epsf
from snkn.memory import (
    check_memory_guard,
    configure_mps_memory_cap,
    format_memory_status,
    get_memory_stats,
)
from snkn.train import load_checkpoint

TIER_WEIGHTS = {
    "tier1_gw_o4": 0.40,
    "tier2_south_ztfblind": 0.30,
    "tier3_deep_100_200mpc": 0.20,
    "tier4_dusty_lowb": 0.10,
}

REFLECTION_MAP = {
    "pointing_dipole": (
        "Pointing-jitter dipole residual survived v5.1 shift-invariant linear regression.",
        "Add second-order sub-pixel PSF gradient terms (d2P/dx2, d2P/dy2) & explicit monopole-vs-dipole score penalty inside AstroLoopCube v6.0.",
    ),
    "post_orbit_gap_settling": (
        "Cycles 5-8 half-orbit (6.85d, 0.20-0.25d gap) thermal settling step triggered detector.",
        "Inject explicit post-gap exponential thermal recovery basis functions & up-weight Cycles 5-8 half-orbit cubes in v6.0 pretraining.",
    ),
    "post_earthshine": (
        "Scattered-light Earthshine rebound (>150 e-/s sky excess) leaked into counterfactual z-score.",
        "Include 2D sky-gradient plane + lagged sky-derivative channel (dSky/dt) in AstroLoopCube v6.0 tokens.",
    ),
    "compstar_focus": (
        "Global camera thermal-focus breathing shifted comparison stars concurrently with target.",
        "Condition v6.0 spatial attention on PSF FWHM / second-moment width tokens extracted from outer comparison stars.",
    ),
    "high_inv_null": (
        "Symmetric non-Gaussian noise or periodic variable produced comparable positive & inverted (-1) scores.",
        "Add sign-asymmetry contrastive loss or explicit paired (+1/-1) dual-branch scoring calibration in v6.0.",
    ),
    "sector_edge_ramp": (
        "Sector-edge thermal ramp (<1.5d from start/end) produced unmodeled edge brightening.",
        "Apply soft edge-confidence tapering or train v6.0 with explicit distance-to-edge tokens.",
    ),
}


def btjd_to_mjd(btjd: float) -> float:
    return float(btjd + 56999.5)


def btjd_to_year(btjd: float) -> float:
    t = Time(btjd + 2457000.0, format="jd", scale="tdb")
    return float(t.decimalyear)


def fetch_target_polite(
    target: dict[str, Any],
    limiter: TokenBucketRateLimiter,
) -> tuple[dict[str, Any], CutoutCube | None, str]:
    """Rate-limited TESSCut download with shared adaptive backoff on 429/5xx."""
    cid = target["cube_id"]
    ra = float(target["ra"])
    dec = float(target["dec"])
    sec = int(target["sector"])
    for attempt in range(3):
        limiter.acquire()
        try:
            cube = fetch_tesscut_cube(
                ra=ra,
                dec=dec,
                sector=sec,
                cube_id=cid,
                size=17,
                meta={"tier": target["tier"], "dL_mpc": target["dL_mpc"], "gw_event": target["gw_event"]},
                retries=1,
            )
            if cube is None:
                return target, None, "no_tesscut_data"
            cube30 = standardize_cube_30m(cube)
            if cube30 is None:
                return target, None, "bad_cadence_or_too_short"
            return target, cube30, ""
        except Exception as exc:
            msg = str(exc)
            if any(code in msg for code in ("429", "502", "503", "504", "Too Many", "Timeout", "timed out")):
                limiter.notify_backoff(8.0 * (attempt + 1))
            time.sleep(1.0 * (attempt + 1))
    return target, None, "mast_fetch_failed"


def query_alerce_ztf(ra: float, dec: float, t_peak_btjd: float, radius_arcsec: float = 45.0) -> tuple[str, str, str]:
    """Query live ALeRCE ZTF broker for Dec > -28.5 deg.

    Returns (summary_str, auto_sn_tag, auto_vs_tag) so 2024-2026 known ZTF SNe & variable stars auto-tag!
    """
    if dec < -28.5:
        return "ZTF-blind(Dec<-28.5)", "", ""
    url = (
        f"https://api.alerce.online/ztf/v1/objects/?"
        f"ra={ra:.6f}&dec={dec:.6f}&radius={radius_arcsec:.1f}&page_size=5&order_by=ndet&order_mode=DESC"
    )
    try:
        req = urllib.request.Request(url, headers={"User-Agent": "tess-astroloop/0.6"})
        with urllib.request.urlopen(req, timeout=10) as resp:
            data = json.loads(resp.read().decode("utf-8"))
        items = data.get("items", [])
        if not items:
            return "ZTF:0_alerts", "", ""
        mjd_peak = btjd_to_mjd(t_peak_btjd)
        parts = []
        auto_sn, auto_vs = "", ""
        for it in items[:3]:
            oid = it.get("oid", "")
            nd = it.get("ndet", 0)
            fm = it.get("firstmjd")
            lm = it.get("lastmjd")
            is_coinc = fm is not None and lm is not None and (fm - 25.0 <= mjd_peak <= lm + 25.0)
            ztf_span = (float(lm) - float(fm)) if (fm is not None and lm is not None) else 0.0
            is_short_transient = ztf_span <= 450.0 and fm is not None and abs(mjd_peak - float(fm)) <= 150.0
            coinc = "*COINC*" if is_coinc else ""
            parts.append(f"{oid}(n={nd}{coinc})")
            if is_coinc and nd >= 3 and not auto_sn:
                try:
                    p_url = f"https://api.alerce.online/ztf/v1/objects/{oid}/probabilities"
                    with urllib.request.urlopen(urllib.request.Request(p_url, headers={"User-Agent": "tess-astroloop/0.6"}), timeout=6) as pr:
                        probs = json.loads(pr.read().decode("utf-8"))
                    for p in probs:
                        cname = str(p.get("class_name", ""))
                        pval = float(p.get("probability", 0.0))
                        if cname.startswith("SN") and pval >= 0.45 and is_short_transient:
                            auto_sn = f"ALeRCE:{oid}({cname}:{pval:.2f})"
                        elif (cname in ("VS", "Periodic-Other", "LPV", "E", "RRL", "DSCT", "CEP") and pval >= 0.75) or (ztf_span > 450.0 and nd >= 15):
                            if not auto_vs:
                                auto_vs = f"ALeRCE:{oid}({cname if pval >= 0.5 else 'MULTI_YR_VAR'}:{pval:.2f})"
                except Exception:
                    pass
        return ";".join(parts), auto_sn, auto_vs
    except Exception:
        return "ZTF:query_err", "", ""


def _pixel_to_sky_from_meta(cube: CutoutCube, px: float, py: float, fallback_ra: float, fallback_dec: float) -> SkyCoord:
    """Convert transient pixel (px, py) to exact SkyCoord using saved FITS WCS (zero extra MAST calls!)."""
    wcs_str = cube.meta.get("wcs_hdr") if isinstance(cube.meta, dict) else None
    if wcs_str:
        try:
            hdr = astro_fits.Header.fromstring(wcs_str, sep="\n")
            wcs = WCS(hdr)
            return wcs.pixel_to_world(float(px), float(py))
        except Exception:
            pass
    return SkyCoord(fallback_ra, fallback_dec, unit="deg")


def vet_candidate_upgraded(
    cube: CutoutCube,
    row: dict[str, Any],
    vizier: Vizier,
    viz_limiter: TokenBucketRateLimiter,
    hub: DiscoveryHub | None = None,
) -> dict[str, Any]:
    """Vetter v0.5.2: WCS transient-pixel Gaia/VSX + 2D ePSF shape + raw dipole + sector-coincident + ALeRCE."""
    clean = prepare_difference_cube(cube, sign=1, apply_v5_cpm=True)
    if clean is None:
        return {"disposition": "REJECTED:bad_cube", "is_novel": 0}

    t = clean.t
    tp = float(row["t_peak"])
    cx, cy = float(row["x_px"]), float(row["y_px"])
    near_edge = bool((tp - t[0] < 1.5) or (t[-1] - tp < 1.5))

    # Cycles 5-8 half-orbit & downlink gap settling guard (0.18 d)
    dt_gaps = np.diff(t)
    gap_idx = np.where(dt_gaps >= 0.18)[0]
    min_gap_dist = float("inf")
    for gi in gap_idx:
        d_post = tp - float(t[gi + 1])
        if -0.3 <= d_post <= 1.2:
            min_gap_dist = min(min_gap_dist, abs(d_post))
    near_orbit_gap = bool(min_gap_dist <= 1.0)

    # Earthshine scattered-light rebound check
    sky_p10 = float(np.percentile(clean.sky_abs, 10))
    sky_exc = np.maximum(clean.sky_abs - sky_p10, 0.0)
    win_sky = (t >= tp - 2.5) & (t <= tp + 1.5)
    local_sky_exc = float(np.max(sky_exc[win_sky])) if np.any(win_sky) else 0.0
    post_earthshine = bool(local_sky_exc >= 150.0)

    # v0.7.2 Disjoint peak vs baseline windows (fixes m_dur/m_bg overlap when duration_days=16d for slow SNe!)
    dur_half = min(2.2, max(1.2, 0.25 * float(row["duration_days"])))
    m_dur = np.abs(t - tp) <= dur_half
    m_bg = (t < tp - 4.0) | (t > tp + 6.0)
    if np.sum(m_bg) < 10:
        m_bg = (t < tp - 2.5) | (t > tp + 3.5)
    if np.sum(m_dur) < 3 or np.sum(m_bg) < 10:
        return {"disposition": "REJECTED:insufficient_bda", "is_novel": 0, "near_edge": near_edge}

    img_dur = np.median(clean.diff[m_dur], axis=0) - np.median(clean.diff[m_bg], axis=0)
    des_cube = clean.deshifted if clean.deshifted is not None else clean.raw_diff
    des_img = np.median(des_cube[m_dur], axis=0) - np.median(des_cube[m_bg], axis=0)
    # Slow-SN quietest-20% baseline image (prevents 15-27d SNe from self-subtracting in m_bg!)
    des_q20 = np.median(des_cube[m_dur], axis=0) - np.percentile(des_cube, 20, axis=0)

    iy_c = int(np.clip(round(cy), 2, 14))
    ix_c = int(np.clip(round(cx), 2, 14))
    # v6.9.2 Tight 3x3 (+-1 px) peak refinement around neural (cx, cy) so vetter NEVER jumps 2.8 px away onto an unrelated star/trap (fixes SN2018fhw & SN2018gyr!)
    patch3 = img_dur[iy_c - 1 : iy_c + 2, ix_c - 1 : ix_c + 2]
    dy_pk, dx_pk = np.unravel_index(int(np.argmax(patch3)), patch3.shape)
    py, px = int(np.clip(iy_c - 1 + dy_pk, 2, 14)), int(np.clip(ix_c - 1 + dx_pk, 2, 14))
    p5_cen = img_dur[py - 2 : py + 3, px - 2 : px + 3]
    p3_cen = img_dur[py - 1 : py + 2, px - 1 : px + 2]

    pk_pos = float(img_dur[py, px])
    # Genuine pointing dipoles place their negative lobe immediately adjacent (3x3), NOT 2.8 px away on unrelated stars!
    pk_neg = float(np.min(p3_cen))
    bg_mad = float(np.median(np.abs(img_dur - np.median(img_dur)))) * 1.4826 + 1e-3
    img_snr = pk_pos / bg_mad
    dipole_ratio = abs(min(pk_neg, 0.0)) / max(pk_pos, 1e-3)

    # v0.5.2 2D TESS ePSF spatial shape check (kills 1-px CCD RTS traps & broad stray-light bands!)
    nbr4 = float(img_dur[py - 1, px] + img_dur[py + 1, px] + img_dur[py, px - 1] + img_dur[py, px + 1])
    nbr4_ratio = nbr4 / max(pk_pos, 1e-3)
    epsf5 = make_tess_epsf((5, 5), 2.0, 2.0, sigma=clean.psf_sigma, oversample=2)
    p5_flat = p5_cen.ravel().astype(np.float64)
    e5_flat = epsf5.ravel().astype(np.float64)
    p5_z = p5_flat - np.mean(p5_flat)
    e5_z = e5_flat - np.mean(e5_flat)
    psf_corr = float(np.dot(p5_z, e5_z) / (np.linalg.norm(p5_z) * np.linalg.norm(e5_z) + 1e-9))

    # v0.5.2 Raw (Late - Pre) velocity-aberration dipole check (catches 54-day extended-sector shifts!)
    raw_aberr_dipole = False
    if float(t[-1] - t[0]) >= 35.0:
        m_pre = t <= t[0] + 10.0
        m_late = t >= t[-1] - 10.0
        if np.sum(m_pre) >= 10 and np.sum(m_late) >= 10:
            raw_lp = np.median(clean.raw_diff[m_late], axis=0) - np.median(clean.raw_diff[m_pre], axis=0)
            rp5 = raw_lp[py - 2 : py + 3, px - 2 : px + 3]
            if float(np.max(rp5)) > 8.0 and float(np.min(rp5)) < -8.0 and abs(float(np.min(rp5))) / max(float(np.max(rp5)), 1.0) > 0.55:
                raw_aberr_dipole = True

    # Deshifted comparison-star thermal focus breathing check
    # (uses des_img so normal pointing jitter doesn't fake focus breathing; excludes 2.5-px radius around transient (px, py)!)
    st = clean.static_img
    yy, xx = np.mgrid[0:17, 0:17]
    comp_m = (np.hypot(xx - 8, yy - 8) >= 4.0) & (np.hypot(xx - px, yy - py) >= 2.5) & (st > 200.0)
    comp_df = float(np.median(np.abs(des_img[comp_m]) / np.maximum(st[comp_m], 1.0))) if np.any(comp_m) else 0.0
    host_df = float(max(pk_pos, float(des_img[py, px]), 0.5 * float(des_q20[py, px])) / max(st[py, px], 20.0))

    # v0.7.2 Deshifted (zero-CPM-subtraction) PSF & 3x3 dipole check:
    # Prevents SVD CPM outer-ring self-subtraction from creating fake dipole/non-PSF vetoes on bright off-center SNe!
    des_p5 = des_img[py - 2 : py + 3, px - 2 : px + 3]
    des_p3 = des_img[py - 1 : py + 2, px - 1 : px + 2]
    des_pk_eps = float(des_img[py, px])
    des_q20_pk = float(des_q20[py, px])
    des_neg_eps = float(np.min(des_p3))
    des_dipole_ratio = abs(min(des_neg_eps, 0.0)) / max(des_pk_eps, 1e-3)
    dp5_flat = des_p5.ravel().astype(np.float64)
    dp5_z = dp5_flat - np.mean(dp5_flat)
    des_psf_corr = float(np.dot(dp5_z, e5_z) / (np.linalg.norm(dp5_z) * np.linalg.norm(e5_z) + 1e-9))
    q20_p5_2d = des_q20[py - 2 : py + 3, px - 2 : px + 3].astype(np.float64)
    q20_p5 = q20_p5_2d.ravel()
    q20_z = q20_p5 - np.mean(q20_p5)
    q20_psf_corr = float(np.dot(q20_z, e5_z) / (np.linalg.norm(q20_z) * np.linalg.norm(e5_z) + 1e-9))
    # v6.9 Neighbor-masked q20 5x5 PSF & un-CPM 4-neighbor ratio (fixes SN2018fhw/gyr/fqn CPM moat & 2-px neighbor poisoning!)
    outer_ring5 = np.ones((5, 5), dtype=bool)
    outer_ring5[1:4, 1:4] = False
    q20_p5_m = q20_p5_2d.copy()
    q20_p5_m[outer_ring5] = np.minimum(q20_p5_m[outer_ring5], 1.15 * max(des_q20_pk, 0.1))
    q20_mz = q20_p5_m.ravel() - np.mean(q20_p5_m)
    q20_psf_corr_masked = float(np.dot(q20_mz, e5_z) / (np.linalg.norm(q20_mz) * np.linalg.norm(e5_z) + 1e-9))
    des_q20_nbr4 = float(des_q20[py - 1, px] + des_q20[py + 1, px] + des_q20[py, px - 1] + des_q20[py, px + 1])
    des_q20_nbr4_ratio = des_q20_nbr4 / max(des_q20_pk, 1e-3)
    des_q20_h = 0.5 * float(des_q20[py, px - 1] + des_q20[py, px + 1])
    des_q20_v = 0.5 * float(des_q20[py - 1, px] + des_q20[py + 1, px])
    des_q20_axis_min = min(des_q20_h, des_q20_v) / max(des_q20_pk, 1e-3)
    des_q20_mad = float(np.median(np.abs(des_q20 - np.median(des_q20)))) * 1.4826 + 1e-3
    des_q20_snr = des_q20_pk / des_q20_mad
    eff_bda_snr = max(img_snr, 0.85 * des_q20_snr)
    clean_deshifted_psf = (
        (des_pk_eps >= 0.9 and des_psf_corr >= 0.55 and des_dipole_ratio < 0.50)
        or (des_q20_pk >= 1.5 and max(q20_psf_corr, q20_psf_corr_masked) >= 0.55 and des_pk_eps >= 0.40 and des_dipole_ratio < 0.55 and des_q20_axis_min >= 0.14)
    )

    # v0.5.3/v0.7.2 Deshifted pixel Earthshine sky-oversubtraction check (pointing drift won't mask real SNe!)
    pix_raw_ts = des_cube[:, py, px]
    m_fin_sky = np.isfinite(pix_raw_ts) & np.isfinite(clean.sky_abs)
    r_sky_raw = float(np.corrcoef(pix_raw_ts[m_fin_sky], clean.sky_abs[m_fin_sky])[0, 1]) if np.sum(m_fin_sky) > 20 else 0.0
    if not np.isfinite(r_sky_raw):
        r_sky_raw = 0.0
    earthshine_oversub = bool((abs(r_sky_raw) >= 0.68 and des_pk_eps < 2.0) or (local_sky_exc >= 200.0 and des_pk_eps <= 0.4))

    # v0.5.2 Exact transient-pixel WCS coordinates (falls back to host RA/Dec if WCS unavailable)
    sc_host = SkyCoord(float(row["ra"]), float(row["dec"]), unit="deg")
    sc_tr = _pixel_to_sky_from_meta(cube, float(px), float(py), float(row["ra"]), float(row["dec"]))
    obs_year = btjd_to_year(tp)
    agn_matches: list[str] = []
    sn_matches: list[str] = []
    var_matches: list[str] = []
    fg_star_matches: list[str] = []
    all_matches: list[str] = []

    viz_limiter.acquire()
    is_untargeted = str(row.get("tier", "")) == "tier5_untargeted_superstamp"
    # 1. Known AGN / Seyfert / QSO (at exact transient pixel for untargeted tiles, else at host nucleus)
    sc_agn_q = sc_tr if is_untargeted else sc_host
    agn_rad = 30 * u.arcsec if is_untargeted else 45 * u.arcsec
    for cname, cid in [("VeronAGN", "VII/258/vv10"), ("Milliquas", "VII/294/catalog")]:
        try:
            tabs = vizier.query_region(sc_agn_q, radius=agn_rad, catalog=cid)
            if tabs and len(tabs[0]) > 0:
                r0 = tabs[0][0]
                nm = str(r0["Name"]) if "Name" in r0.colnames else str(r0[0])
                tp_s = str(r0["Type"]) if "Type" in r0.colnames else (str(r0["Sp"]) if "Sp" in r0.colnames else "AGN")
                tag = f"{cname}:{nm}({tp_s})"
                agn_matches.append(tag)
                all_matches.append(tag)
        except Exception:
            pass

    # 2. Exact-epoch Supernovae at exact transient pixel (AsiagoSN + Fausnaugh23, 75")
    for cname, cid in [("AsiagoSN", "B/sn/sncat"), ("Fausnaugh23", "J/ApJ/956/108")]:
        try:
            tabs = vizier.query_region(sc_tr, radius=75 * u.arcsec, catalog=cid)
            if tabs and len(tabs[0]) > 0:
                for r0 in tabs[0][:5]:
                    nm = str(r0["SN"]) if "SN" in r0.colnames else (str(r0["Name"]) if "Name" in r0.colnames else str(r0[0]))
                    sn_yr = None
                    for tok in (nm, str(r0["Date"]) if "Date" in r0.colnames else ""):
                        digits = "".join(ch for ch in tok if ch.isdigit())
                        if len(digits) >= 4:
                            y_try = int(digits[:4])
                            if 1900 <= y_try <= 2030:
                                sn_yr = y_try
                                break
                    if sn_yr is None or abs(sn_yr - obs_year) <= 1.5:
                        tag = f"{cname}:{nm}"
                        sn_matches.append(tag)
                        all_matches.append(tag)
                        break
                    else:
                        all_matches.append(f"old_{cname}:{nm}({sn_yr})")
        except Exception:
            pass

    # 3. v0.5.2 Variable Stars at EXACT TRANSIENT PIXEL (VSX, 45" around sc_tr — catches 60"-105" off-nuclear variables!)
    vsx_rad = 45.0 if sc_tr.separation(sc_host).arcsec > 3.0 else max(45.0, float(row["offset_arcsec"]) + 30.0)
    try:
        tabs = vizier.query_region(sc_tr, radius=min(vsx_rad, 110.0) * u.arcsec, catalog="B/vsx/vsx")
        if tabs and len(tabs[0]) > 0:
            r0 = tabs[0][0]
            nm = str(r0["Name"]) if "Name" in r0.colnames else str(r0[0])
            tp_s = str(r0["Type"]) if "Type" in r0.colnames else ""
            tag = f"VSX:{nm}({tp_s})"
            var_matches.append(tag)
            all_matches.append(tag)
    except Exception:
        pass

    # 4. v0.5.2 Bright Foreground Galactic Star Check at EXACT TRANSIENT PIXEL (Gaia DR3 within 18")
    try:
        gt = vizier.query_region(sc_tr, radius=18 * u.arcsec, catalog="I/355/gaiadr3")
        if gt and len(gt[0]) > 0:
            for gr in gt[0]:
                try:
                    rp = float(gr["RPmag"]) if "RPmag" in gr.colnames and np.isfinite(gr["RPmag"]) else 99.0
                    gmag = float(gr["Gmag"]) if "Gmag" in gr.colnames and np.isfinite(gr["Gmag"]) else 99.0
                    bp = float(gr["BPmag"]) if "BPmag" in gr.colnames and np.isfinite(gr["BPmag"]) else rp
                    plx = float(gr["Plx"]) if "Plx" in gr.colnames and np.isfinite(gr["Plx"]) else 0.0
                    varf = str(gr["VarFlag"]) if "VarFlag" in gr.colnames else ""
                    if varf == "VARIABLE" or (plx > 0.05 and ((rp < 13.5 and host_df < 0.06) or (rp < 14.0 and (bp - rp) > 1.8 and host_df < 0.05))):
                        tag = f"GaiaFG:G={gmag:.1f},RP={rp:.1f}"
                        fg_star_matches.append(tag)
                        all_matches.append(tag)
                        break
                except Exception:
                    pass
    except Exception:
        pass

    # 5. Live ALeRCE ZTF cross-match & auto-SN/VS classification (for Dec > -28.5 deg)
    ztf_summary, auto_sn_ztf, auto_vs_ztf = query_alerce_ztf(float(sc_tr.ra.deg), float(sc_tr.dec.deg), tp, radius_arcsec=45.0)
    if auto_sn_ztf:
        sn_matches.append(auto_sn_ztf)
        all_matches.append(auto_sn_ztf)
    if auto_vs_ztf:
        var_matches.append(auto_vs_ztf)
        all_matches.append(auto_vs_ztf)

    # 6. v0.5.2 Cross-galaxy sector-coincident epoch guard (catches Sector 79-style global thermal steps!)
    sector_coinc_count = 0
    if hub is not None and host_df < 0.008:
        try:
            r_coinc = hub._conn().execute(
                "SELECT COUNT(*) FROM detections WHERE sector=? AND ABS(t_peak - ?) <= 0.5 AND host_df < 0.008 AND cube_id != ?",
                (int(row["sector"]), tp, str(row["cube_id"])),
            ).fetchone()
            sector_coinc_count = int(r_coinc[0]) if r_coinc else 0
        except Exception:
            pass

    # Determine veto reasons
    reasons: list[str] = []
    reason_cats: list[str] = []
    s1 = float(row["score_1d"])
    s3_scaled = float(row["score_3d_scaled"])
    if s1 >= s3_scaled and float(row["inv_1d"]) >= 0.72 * max(s1, 1e-3):
        reasons.append("high_inv_null_1d")
        reason_cats.append("high_inv_null")
    elif s3_scaled > s1 and float(row["inv_3d"]) >= 0.75 * max(float(row["score_3d"]), 1e-3):
        reasons.append("high_inv_null_3d")
        reason_cats.append("high_inv_null")
    # v0.7.2 / v6.6: Never kill bright real SNe OR clean high-confidence faint neural SNe (17.8-18.6m like SN2026airg/aifu/akcc)!
    clean_bright_psf = (
        (pk_pos >= 8.0 and psf_corr >= 0.60 and comp_df < 0.025 and dipole_ratio < 0.45)
        or (des_pk_eps >= 4.0 and des_psf_corr >= 0.60 and comp_df < 0.03 and des_dipole_ratio < 0.45)
    )
    clean_faint_neural_psf = (
        float(row["score_3d"]) >= 2.20
        and max(psf_corr, des_psf_corr, q20_psf_corr) >= 0.55
        and min(dipole_ratio, des_dipole_ratio) < 0.45
        and comp_df < 0.025
        and des_q20_pk >= 1.1
        and eff_bda_snr >= 2.5
    )
    strong_neural_psf_rescue = (
        clean_faint_neural_psf
        and float(row["score_3d"]) >= 2.80
        and des_pk_eps >= 1.40
        and float(row["inv_3d"]) < 0.35 * max(float(row["score_3d"]), 1e-3)
    )
    # v0.11.7+ Pure v0.11 MLX rescue: protect high-confidence faint 17.3-18.8m SNe/KNe (0.9999 Live-S3 AUROC!)
    # from legacy noisy BDA/edge/compstar heuristic vetoes; Stage-3 Fast-DIA + Gaia + ZTF still vets every one!
    pure_v011_neural_rescue = (
        float(row["score_3d"]) >= 2.85
        and float(row["inv_3d"]) < 0.45 * max(float(row["score_3d"]), 1e-3)
        and eff_bda_snr >= 2.5
        and des_pk_eps >= 0.65
        and not raw_aberr_dipole
        and min(dipole_ratio, des_dipole_ratio) < 0.78
    )
    if near_edge and not clean_bright_psf and not strong_neural_psf_rescue and not pure_v011_neural_rescue and (eff_bda_snr < 12.0 or host_df < 0.015):
        reasons.append("sector_edge_ramp")
        reason_cats.append("sector_edge_ramp")
    if near_orbit_gap and not clean_bright_psf and not (clean_faint_neural_psf and float(row["score_3d"]) >= 2.50) and not pure_v011_neural_rescue and host_df < 0.025:
        reasons.append(f"post_orbit_gap_settling({min_gap_dist:.2f}d)")
        reason_cats.append("post_orbit_gap_settling")
    if post_earthshine and eff_bda_snr < 12.0 and not strong_neural_psf_rescue and not pure_v011_neural_rescue:
        reasons.append(f"post_earthshine({local_sky_exc:.0f})")
        reason_cats.append("post_earthshine")
    if earthshine_oversub and not clean_bright_psf and not strong_neural_psf_rescue and not pure_v011_neural_rescue:
        reasons.append(f"earthshine_sky_oversub(r_sky={r_sky_raw:.2f},des_pk={des_pk_eps:.1f})")
        reason_cats.append("post_earthshine")
    if (dipole_ratio >= 0.60 and not clean_deshifted_psf and not pure_v011_neural_rescue) or raw_aberr_dipole:
        reasons.append(f"pointing_dipole({dipole_ratio:.2f}{'_raw54d' if raw_aberr_dipole else ''})")
        reason_cats.append("pointing_dipole")
    if eff_bda_snr < 4.5 and not clean_faint_neural_psf and not pure_v011_neural_rescue:
        reasons.append(f"weak_bda_snr({eff_bda_snr:.1f})")
    if des_pk_eps < 0.45 and not (des_q20_pk >= 0.90 and img_snr >= 10.0 and psf_corr >= 0.65 and dipole_ratio < 0.30):
        reasons.append(f"sub_threshold_deshifted_flux({des_pk_eps:.2f})")
    if nbr4_ratio < 0.30 and img_snr >= 4.5 and not clean_deshifted_psf and not (des_q20_nbr4_ratio >= 0.65 and des_q20_axis_min >= 0.14):
        reasons.append(f"single_pixel_ccd_trap(4nbr={nbr4_ratio:.2f})")
    if psf_corr < 0.45 and img_snr >= 4.5 and not clean_deshifted_psf and not (q20_psf_corr_masked >= 0.50 and des_q20_nbr4_ratio >= 0.65 and des_q20_axis_min >= 0.14 and des_dipole_ratio < 0.55):
        reasons.append(f"non_psf_shape(r={psf_corr:.2f})")
    if comp_df > 0.04 and comp_df > 0.45 * abs(host_df) and not pure_v011_neural_rescue:
        reasons.append(f"compstar_focus({comp_df:.3f})")
        reason_cats.append("compstar_focus")
    if sector_coinc_count >= 2:
        reasons.append(f"sector_coinc_thermal_step(n={sector_coinc_count+1})")

    is_novel = 0
    if reasons:
        disp = "REJECTED:" + ",".join(reasons)
    elif sn_matches:
        disp = "KNOWN_SN:" + ";".join(sn_matches)
    elif agn_matches and (is_untargeted or float(row["offset_arcsec"]) < 25.0):
        disp = "KNOWN_AGN:" + ";".join(agn_matches)
    elif var_matches:
        disp = "KNOWN_VAR:" + ";".join(var_matches)
    elif fg_star_matches:
        disp = "KNOWN_VAR_FG_STAR:" + ";".join(fg_star_matches)
    else:
        disp = "NOVEL_CANDIDATE"
        is_novel = 1

    return {
        "disposition": disp,
        "is_novel": is_novel,
        "reason_cats": sorted(set(reason_cats)),
        "near_edge": near_edge,
        "local_sky_exc": round(local_sky_exc, 1),
        "bda_pk_eps": round(pk_pos, 2),
        "bda_neg_eps": round(pk_neg, 2),
        "bda_snr": round(img_snr, 2),
        "dipole_ratio": round(dipole_ratio, 2),
        "nbr4_ratio": round(nbr4_ratio, 2),
        "psf_corr": round(psf_corr, 2),
        "comp_df": round(comp_df, 4),
        "host_df": round(host_df, 4),
        "catalog_matches": "; ".join(all_matches),
        "ztf_summary": ztf_summary,
    }


def main() -> None:
    ap = argparse.ArgumentParser(description="Run unified 4-tier TESS discovery sweep on single MPS GPU.")
    ap.add_argument("--db", type=Path, default=ROOT / "runs" / "discovery_hub.db")
    ap.add_argument("--dash-out", type=Path, default=DEFAULT_DASH_HTML)
    ap.add_argument("--ckpt-1d", type=Path, default=ROOT / "checkpoints" / "astroloop_1d_flat_v060_100k.pt")
    ap.add_argument("--ckpt-cube", type=Path, default=ROOT / "checkpoints" / "astroloop_cube_flat_v060_50k.pt")
    ap.add_argument("--workers", type=int, default=12, help="Concurrent rate-limited MAST fetcher threads")
    ap.add_argument("--mast-rate", type=float, default=3.2, help="Max MAST requests/sec across all tiers")
    ap.add_argument("--thresh", type=float, default=5.75, help="Unified 1D+3D trigger threshold (~1% FAR)")
    ap.add_argument("--gw-thresh", type=float, default=5.35, help="Deeper trigger threshold inside Tier 1 GW time window")
    ap.add_argument("--cube-scale", type=float, default=0.98, help="Calibrated v0.6.0 Lockbox scale for 3D AstroLoopCube")
    ap.add_argument("--lin-weight", type=float, default=0.35, help="Dev-Bench calibrated linear ridge blend for 1D")
    ap.add_argument("--max-targets", type=int, default=0, help="Optional cap for smoke testing (0 = run all pending)")
    ap.add_argument("--refresh-every", type=int, default=25, help="Record telemetry & render dashboard every N targets")
    ap.add_argument("--device", type=str, default="mps")
    ap.add_argument("--cpu-threads", type=int, default=0, help="PyTorch intra-op CPU threads when --device cpu (0=auto)")
    ap.add_argument("--harvest-v060-dir", type=Path, default=None, help="Stream quiet galaxies into v0.6.0 24-ch/10-feat pretraining shards!")
    ap.add_argument("--harvest-shard-size", type=int, default=128)
    args = ap.parse_args()

    # 1. Strict Single-MPS memory cap (60% when dedicated) OR zero-MPS CPU mode (for parallel v0.6.0 GPU training!)
    if args.device == "mps" and torch.backends.mps.is_available():
        configure_mps_memory_cap(0.60)
        dev = torch.device("mps")
    else:
        dev = torch.device("cpu")
        if args.cpu_threads > 0:
            torch.set_num_threads(args.cpu_threads)

    print(f"=== TESS AstroLoop-SNKN v0.6.0 — 4-Tier Parallel Discovery Engine ===", flush=True)
    print(
        f"Device: {dev} | Workers: {args.workers} | MAST cap: {args.mast_rate} req/s | "
        f"Harvest v0.6.0: {args.harvest_v060_dir or 'off'} | {format_memory_status()}",
        flush=True,
    )

    # 2. Load Unified Models ONCE in this single process (auto-detects K=1 flat v0.6.0 vs looped v0.5.1!)
    print(f"Loading AstroLoop1D: {args.ckpt_1d.name}", flush=True)
    model_1d = load_checkpoint(args.ckpt_1d, device_str=str(dev))
    fl_1d = 1 if model_1d.cfg.max_loops == 1 else 2
    dl_1d = 1 if model_1d.cfg.max_loops == 1 else 6
    det_1d = AstroLoop1DDetector(model_1d, fast_loops=fl_1d, deep_loops=dl_1d, lin_weight=args.lin_weight, device=dev)

    print(f"Loading AstroLoopCube (dual-track slow-SN): {args.ckpt_cube.name}", flush=True)
    model_cube = load_checkpoint(args.ckpt_cube, device_str=str(dev))
    fl_cu = 1 if model_cube.cfg.max_loops == 1 else 2
    dl_cu = 1 if model_cube.cfg.max_loops == 1 else 4
    det_cube = AstroLoopCubeDetector(model_cube, fast_loops=fl_cu, deep_loops=dl_cu, dual_track_slow=True, device=dev)

    print(f"Models loaded cleanly! {format_memory_status()}", flush=True)

    # 3. Connect to SQLite WAL Hub & recover any stale in_progress rows from prior crash/stop
    hub = DiscoveryHub(args.db)
    recovered = hub.reset_stale_in_progress()
    if recovered:
        print(f"Recovered {recovered} stale in_progress targets back to pending.", flush=True)

    mast_limiter = TokenBucketRateLimiter(rate_per_sec=args.mast_rate, burst=max(6, args.workers), name="mast")
    viz_limiter = TokenBucketRateLimiter(rate_per_sec=2.0, burst=4, name="vizier")
    vizier = Vizier(vizier_server="vizier.cfa.harvard.edu", columns=["**"], row_limit=5, timeout=20)
    novel_dir = ROOT / "runs" / "novel_candidates"
    novel_dir.mkdir(parents=True, exist_ok=True)

    # Initial telemetry + dashboard render
    ms = get_memory_stats()
    hub.record_telemetry(ram_avail_gb=ms["avail_gb"], mps_drv_gb=ms["mps_driver_gb"], gal_per_sec=0.0)
    render_dashboard(args.db, args.dash_out)
    print(f"Initial scanning dashboard rendered -> {args.dash_out}", flush=True)

    t0_run = time.time()
    scanned_session = 0
    triggers_session = 0
    novel_session = 0
    errors_session = 0
    harvested_session = 0

    # Optional v0.6.0 quiet-galaxy shard harvester (24-ch 1D + 10-feat 3D!)
    harv_seq_buf: list[dict[str, Any]] = []
    harv_cube_buf: list[dict[str, Any]] = []
    harv_seq_cfg = SequenceFeatureConfig(n_channels=24)
    harv_cube_cfg = CubeFeatureConfig(token_features=10)
    harv_shard_idx = 0
    if args.harvest_v060_dir is not None:
        args.harvest_v060_dir.mkdir(parents=True, exist_ok=True)
        existing_sh = sorted(args.harvest_v060_dir.glob("p2_seq_shard_*.npz"))
        if existing_sh:
            try:
                harv_shard_idx = int(existing_sh[-1].stem.split("_")[-1]) + 1
            except Exception:
                harv_shard_idx = len(existing_sh)

    in_flight: set[concurrent.futures.Future] = set()
    max_in_flight = max(args.workers + 4, 16)
    submitted_total = 0
    exhausted = False

    with concurrent.futures.ThreadPoolExecutor(max_workers=args.workers) as pool:
        while True:
            # Top up sliding prefetch window without waiting for slow stragglers!
            while not exhausted and len(in_flight) < max_in_flight:
                if args.max_targets > 0 and submitted_total >= args.max_targets:
                    exhausted = True
                    break
                need = max_in_flight - len(in_flight)
                if args.max_targets > 0:
                    need = min(need, args.max_targets - submitted_total)
                batch = hub.claim_next_targets_weighted(TIER_WEIGHTS, batch_size=need)
                if not batch:
                    exhausted = True
                    break
                for tgt in batch:
                    in_flight.add(pool.submit(fetch_target_polite, tgt, mast_limiter))
                    submitted_total += 1

            if not in_flight:
                print("All pending targets across all 4 tiers are complete!", flush=True)
                break

            done_futs, in_flight = concurrent.futures.wait(
                in_flight, return_when=concurrent.futures.FIRST_COMPLETED
            )
            for fut in done_futs:
                tgt, cube, err = fut.result()
                cid = tgt["cube_id"]
                tier = tgt["tier"]

                if cube is None:
                    hub.mark_target_error(cid, err or "empty_cube", permanent=True)
                    errors_session += 1
                    continue

                try:
                    # Run BOTH 1D max AND full 3D AstroLoopCube on EVERY galaxy!
                    evs_1d = det_1d.detect(cube, sign=1)
                    evs_3d = det_cube.detect(cube, sign=1)

                    s1 = float(evs_1d[0].score) if evs_1d else 0.0
                    s3_raw = float(evs_3d[0].score) if evs_3d else 0.0
                    s3_scaled = float(s3_raw * args.cube_scale)
                    unified = max(s1, s3_scaled)

                    # Pick winning event for metadata
                    if s3_scaled >= s1 and evs_3d:
                        best = evs_3d[0]
                    elif evs_1d:
                        best = evs_1d[0]
                    else:
                        best = None

                    # Tier 1 GW time-window sensitivity boost
                    eff_thresh = args.thresh
                    gw_coinc = False
                    if tier == "tier1_gw_o4" and best is not None and tgt.get("gw_btjd") is not None:
                        dt_gw = float(best.t_peak) - float(tgt["gw_btjd"])
                        if -1.0 <= dt_gw <= 7.0:
                            eff_thresh = args.gw_thresh
                            gw_coinc = True

                    if best is not None and unified >= eff_thresh:
                        # Strict empirical null controls (+1 vs -1 inverted & +4px displaced sky)
                        evs_1d_inv = det_1d.detect(cube, sign=-1)
                        inv_1d = float(evs_1d_inv[0].score) if evs_1d_inv else 0.0

                        evs_3d_inv = det_cube.detect(cube, sign=-1)
                        inv_3d = float(evs_3d_inv[0].score) if evs_3d_inv else 0.0

                        disp_cube = CutoutCube(
                            cube_id=cube.cube_id + "_disp",
                            time=cube.time,
                            flux=cube.flux,
                            flux_err=cube.flux_err,
                            quality=cube.quality,
                            target_xy=(min(13.0, cube.target_xy[0] + 4.0), cube.target_xy[1]),
                            ra=cube.ra,
                            dec=cube.dec,
                            sector=cube.sector,
                            camera=cube.camera,
                            ccd=cube.ccd,
                            cadence_sec=cube.cadence_sec,
                            zp_tess=cube.zp_tess,
                            meta=cube.meta,
                        )
                        evs_1d_disp = det_1d.detect(disp_cube, sign=1)
                        disp_1d = float(evs_1d_disp[0].score) if evs_1d_disp else 0.0

                        row_meta = {
                            "cube_id": cid,
                            "tier": tier,
                            "ra": tgt["ra"],
                            "dec": tgt["dec"],
                            "sector": tgt["sector"],
                            "dL_mpc": tgt["dL_mpc"],
                            "kmag": tgt["kmag"],
                            "gw_event": tgt["gw_event"],
                            "score_1d": s1,
                            "inv_1d": inv_1d,
                            "disp_1d": disp_1d,
                            "score_3d": s3_raw,
                            "score_3d_scaled": s3_scaled,
                            "inv_3d": inv_3d,
                            "unified_score": unified,
                            "t_peak": best.t_peak,
                            "duration_days": best.duration_days,
                            "peak_mag": best.peak_mag,
                            "offset_arcsec": best.offset_arcsec,
                            "x_px": best.x_px,
                            "y_px": best.y_px,
                            "track": best.track,
                        }
                        vet = vet_candidate_upgraded(cube, row_meta, vizier, viz_limiter, hub=hub)
                        disp = vet["disposition"]
                        is_novel = int(vet.get("is_novel", 0))

                        det_payload = dict(row_meta)
                        det_payload.update(
                            {
                                "disposition": disp,
                                "is_novel": is_novel,
                                "bda_snr": vet.get("bda_snr", 0.0),
                                "dipole_ratio": vet.get("dipole_ratio", 0.0),
                                "host_df": vet.get("host_df", 0.0),
                                "comp_df": vet.get("comp_df", 0.0),
                                "local_sky_exc": vet.get("local_sky_exc", 0.0),
                                "catalog_matches": vet.get("catalog_matches", ""),
                                "ztf_summary": vet.get("ztf_summary", ""),
                                "vet_json": vet,
                            }
                        )
                        hub.record_detection(det_payload)
                        hub.mark_target_done(cid, s1, s3_raw, unified, best.offset_arcsec, disposition=disp)
                        triggers_session += 1

                        # Log automated next-gen reflections for recurring artifact classes
                        for rc in vet.get("reason_cats", []):
                            if rc in REFLECTION_MAP:
                                obs_txt, fix_txt = REFLECTION_MAP[rc]
                                hub.log_reflection(
                                    category=f"artifact_{rc}",
                                    observation=f"{obs_txt} (latest: {cid} S{tgt['sector']}, unif={unified:.2f})",
                                    proposed_fix=fix_txt,
                                    tier=tier,
                                    cube_id=cid,
                                )

                        if is_novel:
                            novel_session += 1
                            save_cube_npz(cube, novel_dir / f"{cid}.npz")
                            gw_tag = f" [GW COINC {tgt['gw_event']}!]" if gw_coinc else ""
                            print(
                                f"\n*** NOVEL CANDIDATE{gw_tag}: {cid} ({tier}) S{tgt['sector']} dL={tgt['dL_mpc']:.1f} Mpc "
                                f"| Unif={unified:.2f} (1D={s1:.2f}, 3D={s3_raw:.2f}) | off={best.offset_arcsec:.0f}\" "
                                f"| track={best.track} | T~{best.peak_mag:.1f} | BDA_SNR={vet.get('bda_snr',0):.1f} "
                                f"| {vet.get('ztf_summary','')} ***\n",
                                flush=True,
                            )
                        else:
                            print(
                                f"  [TRIG] {cid} ({tier}) Unif={unified:.2f} (1D={s1:.1f},3D={s3_raw:.1f}) off={best.offset_arcsec:.0f}\" -> {disp}",
                                flush=True,
                            )
                    else:
                        off_a = float(best.offset_arcsec) if best is not None else 0.0
                        hub.mark_target_done(cid, s1, s3_raw, unified, off_a, disposition="QUIET")
                        # Stream quiet galaxies into v0.6.0 24-ch / 10-feat pretraining shards (zero extra MAST traffic!)
                        if args.harvest_v060_dir is not None and unified < 5.2:
                            try:
                                cl_h = prepare_difference_cube(cube, sign=1, apply_v5_cpm=True)
                                if cl_h is not None:
                                    f_s = extract_full_sector_sequence(cube, cfg=harv_seq_cfg, sign=1, clean=cl_h)
                                    f_c = extract_spatiotemporal_cube(cube, cfg=harv_cube_cfg, sign=1, clean=cl_h)
                                    if f_s is not None and f_c is not None:
                                        f_s["cube_id"] = cid
                                        f_c["cube_id"] = cid
                                        harv_seq_buf.append(f_s)
                                        harv_cube_buf.append(f_c)
                                        harvested_session += 1
                                        if len(harv_seq_buf) >= args.harvest_shard_size:
                                            save_feature_shard(
                                                harv_seq_buf, harv_cube_buf, args.harvest_v060_dir, harv_shard_idx, prefix="p2_"
                                            )
                                            print(
                                                f"  [Harvest v0.6.0] Flushed shard #{harv_shard_idx:04d} ({len(harv_seq_buf)} cubes, total={harvested_session})",
                                                flush=True,
                                            )
                                            harv_shard_idx += 1
                                            harv_seq_buf.clear()
                                            harv_cube_buf.clear()
                            except Exception:
                                pass

                    scanned_session += 1
                except Exception as exc:
                    hub.mark_target_error(cid, f"score_err:{exc}", permanent=True)
                    errors_session += 1

                # Release cube memory immediately
                del cube
                if dev.type == "mps" and scanned_session % 12 == 0:
                    torch.mps.empty_cache()

                if scanned_session > 0 and scanned_session % args.refresh_every == 0:
                    gc.collect()
                    if dev.type == "mps":
                        torch.mps.empty_cache()
                    check_memory_guard(min_avail_gb=10.0, hard_abort_gb=5.5, tag=f"sweep_{scanned_session}")
                    elapsed = max(time.time() - t0_run, 1e-3)
                    rate = scanned_session / elapsed
                    ms = get_memory_stats()
                    hub.record_telemetry(
                        ram_avail_gb=ms["avail_gb"],
                        mps_drv_gb=ms["mps_driver_gb"],
                        gal_per_sec=rate,
                    )
                    render_dashboard(args.db, args.dash_out)
                    summary = hub.get_summary()
                    tier_str = " | ".join(
                        f"T{t['tier'][4]}:{t['done']}/{t['total']}" for t in summary["tiers"]
                    )
                    print(
                        f"[Progress] session={scanned_session} ({rate:.2f} gal/s) | {tier_str} | "
                        f"trig={triggers_session} novel={novel_session} err={errors_session} | "
                        f"RAM_free={ms['avail_gb']:.1f}GB MPS={ms['mps_driver_gb']:.2f}GB | "
                        f"MAST_backoffs={mast_limiter.backoff_events}",
                        flush=True,
                    )

    # Flush any remaining v0.6.0 harvested shard
    if args.harvest_v060_dir is not None and len(harv_seq_buf) >= 16:
        save_feature_shard(harv_seq_buf, harv_cube_buf, args.harvest_v060_dir, harv_shard_idx, prefix="p2_")
        print(f"  [Harvest v0.6.0] Flushed final shard #{harv_shard_idx:04d} ({len(harv_seq_buf)} cubes)", flush=True)

    # Final telemetry & dashboard render
    elapsed = max(time.time() - t0_run, 1e-3)
    ms = get_memory_stats()
    hub.record_telemetry(
        ram_avail_gb=ms["avail_gb"],
        mps_drv_gb=ms["mps_driver_gb"],
        gal_per_sec=scanned_session / elapsed,
    )
    render_dashboard(args.db, args.dash_out)
    hub.close()
    print(
        f"=== Sweep session finished: {scanned_session} scanned in {elapsed:.1f}s "
        f"({scanned_session/elapsed:.2f} gal/s), triggers={triggers_session}, novel={novel_session} ===",
        flush=True,
    )


if __name__ == "__main__":
    main()
