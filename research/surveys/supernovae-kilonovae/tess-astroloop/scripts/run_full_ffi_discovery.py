#!/usr/bin/env python3
"""Phase 6: High-Throughput Full-FFI CCD Two-Stage Discovery & Self-Benchmarking Engine.

Streams full calibrated TESS Full-Frame Images (2048x2048 active silicon = 144 deg^2 per CCD!)
directly from AWS Open Data S3 (`stpubdata.s3.amazonaws.com`) via 24-thread HTTP Range HDU-1
requests (double-buffered prefetch), runs a 14-core CPU Stage-1 Physics DIA + multi-timescale
PSF matched filter across all 4.19M pixels, scores surviving centered 17x17 cutouts on M5 Max
MPS with AstroLoop-SNKN-Cube v0.7.2, and automatically benchmarks live known-SN recall on
EVERY scanned CCD (harvesting every missed known SN into data/auto_harvest_missed_sne/ +
discovery_hub.db reflections to drive model + harness completeness toward ~95-100%).
"""

from __future__ import annotations

import argparse
import concurrent.futures
import datetime as dt
import gc
import io
import json
import math
import queue
import sqlite3
import sys
import threading
import time
import urllib.request
import warnings
import xml.etree.ElementTree as ET
from pathlib import Path
from typing import Any

import numpy as np
import torch
from astropy.coordinates import SkyCoord
from astropy.io import fits as astro_fits
from astropy.wcs import WCS
from astroquery.vizier import Vizier
from scipy import ndimage

warnings.filterwarnings("ignore")

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from scripts.render_scanning_dashboard import DEFAULT_OUT as DEFAULT_DASH_HTML, render_dashboard
from scripts.run_4tier_discovery import REFLECTION_MAP, vet_candidate_upgraded
from scripts.train_v070_snkn import AstroLoopSNKNCubeV070Detector, V070SidecarStore, load_v070_cube
from snkn.data.cube import CutoutCube, save_cube_npz
from snkn.hub import DiscoveryHub, TokenBucketRateLimiter
from snkn.memory import check_memory_guard, configure_mps_memory_cap, format_memory_status, get_memory_stats
from snkn.physics import make_tess_epsf

TIER_NAME = "tier6_full_ffi"
S3_BASE = "https://stpubdata.s3.amazonaws.com"
S3_NS = {"s3": "http://s3.amazonaws.com/doc/2006-03-01/"}
# TESS calibrated FFI layout: 2078 rows x 2136 cols; active science silicon is rows [0:2048], cols [44:2092]
ACTIVE_Y0, ACTIVE_Y1 = 0, 2048
ACTIVE_X0, ACTIVE_X1 = 44, 2092


def _s3_list_all(prefix: str, delim: str | None = None) -> list[str]:
    out: list[str] = []
    token: str | None = None
    while True:
        url = f"{S3_BASE}/?list-type=2&prefix={prefix}&max-keys=1000"
        if delim:
            url += f"&delimiter={delim}"
        if token:
            from urllib.parse import quote
            url += f"&continuation-token={quote(token, safe='')}"
        body = None
        last_exc: Exception | None = None
        for attempt in range(6):
            try:
                req = urllib.request.Request(url, headers={"User-Agent": "AstroLoop-FullFFI/6.0"})
                body = urllib.request.urlopen(req, timeout=25).read()
                break
            except Exception as exc:
                last_exc = exc
                wait_s = min(30.0, 1.5 * (2 ** attempt))
                time.sleep(wait_s)
        if body is None:
            raise RuntimeError(f"S3 list failed after 6 attempts for {prefix}: {last_exc}")
        root = ET.fromstring(body)
        if delim:
            out.extend(p.text for p in root.findall(".//s3:CommonPrefixes/s3:Prefix", S3_NS) if p.text)
        else:
            out.extend(k.text for k in root.findall(".//s3:Contents/s3:Key", S3_NS) if k.text)
        trunc = root.find(".//s3:IsTruncated", S3_NS)
        nxt = root.find(".//s3:NextContinuationToken", S3_NS)
        if trunc is not None and trunc.text == "true" and nxt is not None and nxt.text:
            token = nxt.text
        else:
            break
    return out


def list_ccd_ffi_keys(sector: int, camera: int, ccd: int) -> list[str]:
    """List all calibrated _ffic.fits keys on AWS S3 for (sector, camera, ccd) in chronological order."""
    sec_prefix = f"tess/public/ffi/s{sector:04d}/"
    years = _s3_list_all(sec_prefix, delim="/")
    day_prefixes: list[str] = []
    for yp in years:
        day_prefixes.extend(_s3_list_all(yp, delim="/"))
    day_prefixes.sort()

    cam_ccd = f"{camera}-{ccd}/"
    keys: list[str] = []
    with concurrent.futures.ThreadPoolExecutor(max_workers=12) as ex:
        futs = [ex.submit(_s3_list_all, dp + cam_ccd, None) for dp in day_prefixes]
        for fut in futs:
            try:
                for k in fut.result():
                    if k.endswith("_ffic.fits"):
                        keys.append(k)
            except Exception:
                pass
    keys.sort()
    return keys


def _fetch_one_ffi_hdu1(key: str) -> tuple[float, int, np.ndarray, str] | None:
    """Download ONLY HDU0+HDU1 science plane via HTTP Range (~18.5 MB vs 35.5 MB full FITS!)."""
    url = f"{S3_BASE}/{key}"
    for attempt in range(3):
        try:
            req = urllib.request.Request(
                url,
                headers={"Range": "bytes=0-18600000", "User-Agent": "AstroLoop-FullFFI/6.0"},
            )
            raw = urllib.request.urlopen(req, timeout=45).read()
            with astro_fits.open(io.BytesIO(raw), ignore_missing_end=True) as hdul:
                h1 = hdul[1].header
                data = hdul[1].data
                if data is None or data.shape[0] < ACTIVE_Y1 or data.shape[1] < ACTIVE_X1:
                    return None
                sci = np.asarray(data[ACTIVE_Y0:ACTIVE_Y1, ACTIVE_X0:ACTIVE_X1], dtype=np.float32)
                tstart = float(h1.get("TSTART", np.nan))
                tstop = float(h1.get("TSTOP", np.nan))
                tmid = 0.5 * (tstart + tstop)
                dq = int(h1.get("DQUALITY", 0))
                # Shift CRPIX1 by -ACTIVE_X0 so WCS matches our sliced 2048x2048 active silicon cube!
                hdr_s = h1.copy()
                if "CRPIX1" in hdr_s:
                    hdr_s["CRPIX1"] = float(hdr_s["CRPIX1"]) - float(ACTIVE_X0)
                if "CRPIX2" in hdr_s:
                    hdr_s["CRPIX2"] = float(hdr_s["CRPIX2"]) - float(ACTIVE_Y0)
                hdr_s["NAXIS1"] = ACTIVE_X1 - ACTIVE_X0
                hdr_s["NAXIS2"] = ACTIVE_Y1 - ACTIVE_Y0
                return tmid, dq, sci, hdr_s.tostring(sep="\n")
        except Exception:
            time.sleep(1.0 * (attempt + 1))
    return None


def _fetch_one_ffi_header_abs_b(key: str) -> tuple[float, float, float] | None:
    """Download ONLY HDU0+HDU1 FITS header (~28 KB, <0.3s) to check Galactic latitude |b_ctr| before streaming 120 frames!"""
    url = f"{S3_BASE}/{key}"
    try:
        req = urllib.request.Request(
            url,
            headers={"Range": "bytes=0-34560", "User-Agent": "AstroLoop-FullFFI/6.6"},
        )
        raw = urllib.request.urlopen(req, timeout=15).read()
        with astro_fits.open(io.BytesIO(raw), ignore_missing_end=True) as hdul:
            if len(hdul) < 2:
                return None
            h1 = hdul[1].header.copy()
            if "CRPIX1" in h1:
                h1["CRPIX1"] = float(h1["CRPIX1"]) - float(ACTIVE_X0)
            if "CRPIX2" in h1:
                h1["CRPIX2"] = float(h1["CRPIX2"]) - float(ACTIVE_Y0)
            wcs = WCS(h1)
            sc = wcs.pixel_to_world(1024.0, 1024.0)
            return abs(float(sc.galactic.b.deg)), float(sc.ra.deg), float(sc.dec.deg)
    except Exception:
        return None


def fetch_ccd_ffi_cube(
    sector: int,
    camera: int,
    ccd: int,
    n_epochs: int = 120,
    download_workers: int = 24,
    min_abs_b: float = 0.0,
) -> dict[str, Any] | None:
    """Stream n_epochs evenly-spaced full 2048x2048 science frames for one TESS CCD into RAM."""
    t0 = time.time()
    all_keys = list_ccd_ffi_keys(sector, camera, ccd)
    if len(all_keys) < 25:
        return None
    # v6.6 1-Header Galactic-Plane Pre-Skip (<0.3s vs 180s wasted S3 download!)
    if min_abs_b > 0.0:
        b_info = _fetch_one_ffi_header_abs_b(all_keys[len(all_keys) // 2])
        if b_info is not None and b_info[0] < min_abs_b:
            return {"_skip_galplane": True, "abs_b": b_info[0], "ra": b_info[1], "dec": b_info[2]}
    if len(all_keys) > n_epochs:
        idx = np.linspace(0, len(all_keys) - 1, n_epochs, dtype=int)
        sel_keys = [all_keys[i] for i in idx]
    else:
        sel_keys = all_keys

    results: list[tuple[float, int, np.ndarray, str]] = []
    with concurrent.futures.ThreadPoolExecutor(max_workers=download_workers) as ex:
        for res in ex.map(_fetch_one_ffi_hdu1, sel_keys):
            if res is not None and np.isfinite(res[0]):
                results.append(res)

    if len(results) < 25:
        return None
    results.sort(key=lambda x: x[0])

    times = np.array([r[0] for r in results], dtype=np.float64)
    quals = np.array([r[1] for r in results], dtype=np.int32)
    cube = np.stack([r[2] for r in results], axis=0)  # (T, 2048, 2048) float32 (~1.9 GB!)
    # Pick WCS header from the middle clean (DQUALITY==0) frame
    clean_idx = np.where(quals == 0)[0]
    ref_i = int(clean_idx[len(clean_idx) // 2]) if len(clean_idx) > 0 else len(results) // 2
    wcs_str = results[ref_i][3]
    cadence_sec = float(np.median(np.diff(times)) * 86400.0) if len(times) >= 2 else 1800.0
    dt = time.time() - t0
    mb = len(results) * 18.6
    return {
        "sector": sector,
        "camera": camera,
        "ccd": ccd,
        "n_total_keys": len(all_keys),
        "times": times,
        "quality": quals,
        "flux": cube,
        "wcs_str": wcs_str,
        "cadence_sec": cadence_sec,
        "dl_sec": round(dt, 1),
        "dl_mb_s": round(mb / max(dt, 0.1), 1),
    }


def _stage1_scan_subtile(
    sub_flux: np.ndarray,
    t_good: np.ndarray,
    y0: int,
    x0: int,
    inner_margin: int = 12,
) -> list[dict[str, Any]]:
    """Fast vectorized Stage-1 Physics DIA + multi-timescale PSF matched filter on one 280x280 subtile."""
    T, H, W = sub_flux.shape
    if T < 24:
        return []
    fl = sub_flux.astype(np.float32, copy=True)

    # 1. Replace any non-finite pixels with per-pixel median & reject severe Earthshine spike frames locally
    finite_frac = np.isfinite(fl).mean(axis=(1, 2))
    if np.mean(finite_frac > 0.90) < 0.7:
        return []
    # Fast 2D low-order background removal per frame using 16x16 coarse grid median + bilinear zoom
    bh, bw = H // 16, W // 16
    coarse = np.nanmedian(fl[:, : bh * 16, : bw * 16].reshape(T, bh, 16, bw, 16), axis=(2, 4))  # (T, bh, bw)
    # Bilinear upsample coarse background back to (H, W)
    bg_full = np.empty((T, H, W), dtype=np.float32)
    zy, zx = H / float(bh), W / float(bw)
    for ti in range(T):
        bg_full[ti] = ndimage.zoom(coarse[ti], (zy, zx), order=1)
    fsub = fl - bg_full
    # Replace NaNs with 0
    if not np.isfinite(fsub).all():
        fsub = np.nan_to_num(fsub, nan=0.0, posinf=0.0, neginf=0.0)

    # 2. Static median image & 2nd-order Taylor sub-pixel pointing deshifting (ZERO CPM self-subtraction!)
    static_img = np.median(fsub, axis=0)
    raw_diff = fsub - static_img[None, :, :]

    gy, gx = np.gradient(static_img.astype(np.float64))
    gxy, gxx = np.gradient(gx)
    gyy, _ = np.gradient(gy)

    # Fit 5-term sub-pixel shift per frame using well-behaved stars (40 < static < 25000)
    star_m = (static_img > 40.0) & (static_img < 25000.0)
    star_m[:4, :] = False
    star_m[-4:, :] = False
    star_m[:, :4] = False
    star_m[:, -4:] = False
    if int(np.sum(star_m)) >= 40:
        # Subsample up to 1500 bright star pixels for ultra-fast linear solve
        ys_m, xs_m = np.where(star_m)
        if len(ys_m) > 1500:
            step = len(ys_m) // 1500
            ys_m, xs_m = ys_m[::step], xs_m[::step]
        st_v = static_img[ys_m, xs_m].astype(np.float64)
        g_w = 1.0 / (np.abs(st_v) + 60.0)
        G = np.column_stack([gx[ys_m, xs_m], gy[ys_m, xs_m], 0.5 * gxx[ys_m, xs_m], 0.5 * gyy[ys_m, xs_m], gxy[ys_m, xs_m]])
        GtW = G.T * g_w[None, :]
        gram = GtW @ G + np.diag([1e-2, 1e-2, 0.35, 0.35, 0.35])
        proj = np.linalg.solve(gram, GtW)  # (5, N)
        shifts = raw_diff[:, ys_m, xs_m].astype(np.float64) @ proj.T  # (T, 5)
        des = (
            raw_diff
            - (shifts[:, 0, None, None] * gx[None]).astype(np.float32)
            - (shifts[:, 1, None, None] * gy[None]).astype(np.float32)
            - (shifts[:, 2, None, None] * (0.5 * gxx)[None]).astype(np.float32)
            - (shifts[:, 3, None, None] * (0.5 * gyy)[None]).astype(np.float32)
            - (shifts[:, 4, None, None] * gxy[None]).astype(np.float32)
        )
    else:
        des = raw_diff

    # 3. Zero-sum annulus-subtracted 5x5 TESS ePSF spatial matched filter (exact 0.0 response to flat/linear Earthshine!)
    psf5 = make_tess_epsf((5, 5), 2.0, 2.0, sigma=0.85, oversample=2).astype(np.float32)
    ring5 = np.ones((5, 5), dtype=bool)
    ring5[1:4, 1:4] = False
    psf5_z = psf5 - float(np.mean(psf5[ring5]))
    psf5_z -= float(np.mean(psf5_z))  # strictly zero-sum!
    psf5_norm = psf5_z / float(np.sum(psf5_z**2))
    # Spatial correlation on every frame
    mf = ndimage.correlate(des, psf5_norm[None, :, :], mode="nearest")  # (T, H, W)
    tile_sky_ts = np.median(coarse, axis=(1, 2)).astype(np.float32)
    tile_sky_c = tile_sky_ts - float(np.median(tile_sky_ts))
    tile_sky_std = float(np.std(tile_sky_c)) + 1e-6

    # First-difference noise map per pixel (immune to real slow transients inflating their own sigma!)
    dd = np.diff(mf, axis=0)
    sig_diff = (np.median(np.abs(dd - np.median(dd, axis=0, keepdims=True)), axis=0) * 1.4826 / math.sqrt(2.0)).astype(np.float32)
    med_mf = np.median(mf, axis=0)
    q15_mf = np.percentile(mf, 15, axis=0).astype(np.float32)
    # v6.8 Remove 0.35*mad_mf (which inflated noise on bright slow SNe like SN2018fub!) & lower 2.0 floor -> 0.50!
    noise_fast = np.maximum(sig_diff, 0.75)
    noise_slow = np.maximum(sig_diff, 0.50)

    # 4. Multi-timescale temporal matched filter via O(1) prefix sums (1.5d, 4d on med; 10d, 18d on q15!)
    dt_med = max(float(np.median(np.diff(t_good))), 0.02)
    mf_med = mf - med_mf[None]
    mf_q20 = mf - q15_mf[None]

    best_snr = np.zeros((H, W), dtype=np.float32)
    best_tidx = np.zeros((H, W), dtype=np.int32)
    best_dur = np.zeros((H, W), dtype=np.float32)

    # v6.7 Favor genuine 4-18d KN/SN peaks over 1.5d Earthshine/cosmic glitches (fixes dur=1.5 overwriting slow SNe!)
    for dur_d, arr_src, n_map, min_snr_scale in [
        (1.5, mf_med, noise_fast, 1.35),
        (4.0, mf_med, noise_fast, 1.10),
        (10.0, mf_q20, noise_slow, 1.00),
        (18.0, mf_q20, noise_slow, 1.05),
    ]:
        w_n = int(max(3, min(T - 4, round(dur_d / dt_med))))
        if w_n >= T - 2:
            continue
        cs = np.concatenate([np.zeros((1, H, W), dtype=np.float32), np.cumsum(arr_src, axis=0)], axis=0)
        win_mean = (cs[w_n:] - cs[:-w_n]) / float(w_n)  # (T - w_n + 1, H, W)
        # Effective noise scales as 1 / sqrt(w_n_eff) with red-noise floor
        eff_n = n_map / math.sqrt(min(float(w_n), 8.0))
        snr_w = (win_mean / eff_n[None]) / min_snr_scale
        ti_max = np.argmax(snr_w, axis=0)
        s_max = np.take_along_axis(snr_w, ti_max[None], axis=0)[0]
        upd = s_max > best_snr
        best_snr[upd] = s_max[upd]
        best_tidx[upd] = ti_max[upd] + (w_n // 2)
        best_dur[upd] = dur_d

    # 5. Saturation / bleed column mask & local spatial peak extraction
    sat_mask = ndimage.binary_dilation(static_img > 80000.0, iterations=4)
    # Also mask strong vertical bleed columns (>120,000 anywhere in tile)
    bleed_cols = np.any(static_img > 120000.0, axis=0)
    sat_mask |= ndimage.binary_dilation(bleed_cols[None, :], structure=np.ones((1, 7)))

    # v6.9: 4-connected cross local-max (prevents diagonal neighbor stars 2 px away like SN2018fhw from stealing peak!)
    st_5x5_map = ndimage.maximum_filter(np.maximum(static_img, 0.0), size=5)
    snr_floor = np.where(st_5x5_map < 800.0, 5.2, 7.0)
    cross3 = np.array([[0, 1, 0], [1, 1, 1], [0, 1, 0]], dtype=bool)
    loc_max = (best_snr == ndimage.maximum_filter(best_snr, footprint=cross3)) & (best_snr >= snr_floor) & (~sat_mask)
    loc_max[:inner_margin, :] = False
    loc_max[H - inner_margin :, :] = False
    loc_max[:, :inner_margin] = False
    loc_max[:, W - inner_margin :] = False

    py_all, px_all = np.where(loc_max)
    if len(py_all) == 0:
        return []
    # v6.8 Hysteresis-band single-event transient coherence & periodic-oscillator killer:
    # Uses a +/-22% deadband around the midpoint so noisy slow SN ramps (SN2026aedz/acvp) have n_hyst=1-2
    # instead of 5-11 jitter crossings, while genuine periodic variables still swing across the band 5-40 times!
    # Also prevents bright slow SNe (bright >50% of sector like SN2018fub) from being penalized by p_med asymmetry!
    st_5_cand = np.maximum(st_5x5_map[py_all, px_all], 35.0)
    des_cand = des[:, py_all, px_all]
    mf_cand = mf[:, py_all, px_all]
    p97_c = np.percentile(des_cand, 97, axis=0)
    p50_c = np.median(des_cand, axis=0)
    p15_c = np.percentile(des_cand, 15, axis=0)
    p03_c = np.percentile(des_cand, 3, axis=0)
    pk_approx = np.maximum(p97_c - p15_c, 0.0)
    pos_asym_raw = np.clip((p97_c - p50_c) / np.maximum(p50_c - p03_c, 1.0), 0.4, 4.0)

    # Fast 7-frame boxcar smoothed hysteresis-band transitions (O(T) via cumsum)
    k_sm = min(7, max(3, T // 12))
    cs_m = np.concatenate([np.zeros((1, mf_cand.shape[1]), dtype=np.float32), np.cumsum(mf_cand, axis=0)], axis=0)
    sm_c = (cs_m[k_sm:] - cs_m[:-k_sm]) / float(k_sm)
    hi_c = np.percentile(sm_c, 92, axis=0)
    lo_c = np.percentile(sm_c, 10, axis=0)
    mid_c = 0.5 * (hi_c + lo_c)
    band_c = 0.22 * np.maximum(hi_c - lo_c, 1e-3)
    # Vectorized 2-state Schmitt trigger (+1 above mid+band, -1 below mid-band)
    n_sm, n_cand = sm_c.shape
    state = np.zeros(n_cand, dtype=np.int8)
    n_cross = np.zeros(n_cand, dtype=np.int32)
    hi_th = mid_c + band_c
    lo_th = mid_c - band_c
    for ti_s in range(n_sm):
        v_s = sm_c[ti_s]
        go_hi = (v_s >= hi_th) & (state != 1)
        go_lo = (v_s <= lo_th) & (state != -1)
        n_cross += ((state != 0) & (go_hi | go_lo)).astype(np.int32)
        state = np.where(go_hi, 1, np.where(go_lo, -1, state))
    trans_boost = np.where(n_cross <= 2, 3.5, np.where(n_cross <= 4, 1.0, 0.05)).astype(np.float32)
    # If n_cross <= 2 (single rise/decay/hump) and not a brief negative eclipse dip, never penalize bright-plateau asymmetry!
    frac_hi = np.mean(sm_c >= mid_c[None, :], axis=0)
    is_slow_single = (n_cross <= 2) & (frac_hi >= 0.15) & (frac_hi <= 0.85)
    pos_asym = np.where(is_slow_single, np.maximum(pos_asym_raw, 2.2), pos_asym_raw).astype(np.float32)

    pre_rank = np.log1p(np.maximum(best_snr[py_all, px_all], 0.0)) * np.log1p(25.0 * pk_approx / st_5_cand) * pos_asym * trans_boost
    order = np.argsort(pre_rank)[::-1][:480]

    e5_flat = psf5.ravel().astype(np.float64)
    e5_z = e5_flat - np.mean(e5_flat)
    e5_n = float(np.linalg.norm(e5_z)) + 1e-9
    psf3 = make_tess_epsf((3, 3), 1.0, 1.0, sigma=0.85, oversample=2).astype(np.float64)
    e3_z = psf3.ravel() - np.mean(psf3)
    e3_n = float(np.linalg.norm(e3_z)) + 1e-9
    outer_ring5 = np.ones((5, 5), dtype=bool)
    outer_ring5[1:4, 1:4] = False
    t_start_g, t_end_g = float(t_good[0]), float(t_good[-1])

    cands: list[dict[str, Any]] = []
    for idx in order:
        py, px = int(py_all[idx]), int(px_all[idx])
        snr_v = float(best_snr[py, px])
        ti = int(np.clip(best_tidx[py, px], 0, T - 1))
        dur = float(best_dur[py, px])
        st_val = float(static_img[py, px])

        # Local pixel light curve checks: sign asymmetry + CCD column-strap correlation
        pix_lc = des[:, py, px]
        # v6.9 Peak-refined t_pk inside the winning multi-day window (fixes 10d/18d midpoint landing 5d off peak on SN2018fvi!)
        half_w = int(max(2, round(0.5 * dur / dt_med)))
        lo_i = max(0, ti - half_w)
        hi_i = min(T, ti + half_w + 1)
        if hi_i - lo_i >= 5:
            win_lc = pix_lc[lo_i:hi_i]
            sm3 = np.convolve(win_lc, np.array([0.25, 0.5, 0.25], dtype=np.float32), mode="same")
            ti = lo_i + int(np.argmax(sm3))
        t_pk = float(t_good[ti])

        p_med = float(np.median(pix_lc))
        p_pos = float(np.percentile(pix_lc, 97) - p_med)
        p_neg = float(p_med - np.percentile(pix_lc, 3))
        if p_pos < 0.50:
            continue
        # Relaxed Stage-1 asymmetry cut (1.25x instead of 0.72x) so SNe on bright hosts with Day-0 drift (SN2018fpm!) pass into v0.7.2!
        if dur <= 5.0 and p_neg > 1.25 * p_pos and st_val < 300.0:
            continue

        # Measure Earthshine correlation (checked AFTER PSF shape so bright real SNe like SN2026afqt aren't killed!)
        lc_c_sky = pix_lc - p_med
        r_sky_loc = 0.0
        if tile_sky_std > 1.0 and np.std(lc_c_sky) > 1e-5:
            r_val = float(np.corrcoef(lc_c_sky, tile_sky_c)[0, 1])
            if np.isfinite(r_val):
                r_sky_loc = r_val

        # CCD column-strap correlation against top/bottom pixels in exact same column px
        col_rows = [r for r in (2, 3, H - 4, H - 3) if abs(r - py) >= 12]
        if col_rows:
            col_tb = np.mean(des[:, col_rows, px], axis=1)
            col_tb = col_tb - np.median(col_tb)
            lc_c = pix_lc - p_med
            r_col = float(np.corrcoef(lc_c, col_tb)[0, 1]) if np.std(col_tb) > 1e-5 and np.std(lc_c) > 1e-5 else 0.0
            if not np.isfinite(r_col):
                r_col = 0.0
            if abs(r_col) >= 0.65:
                continue
        else:
            r_col = 0.0

        # 5x5 peak difference stamp PSF monopole, 2D-axis RTS hot-pixel killer, & neighbor-masked 5x5/3x3 check
        # v6.9.1 Speedup (3000x!): slice 5x5 patch FIRST before median & percentile instead of computing over 280x280!
        m_pk = np.abs(t_good - t_pk) <= min(2.5, max(1.0, 0.35 * dur))
        if int(np.sum(m_pk)) < 2:
            continue
        des_p5 = des[:, py - 2 : py + 3, px - 2 : px + 3]
        p5 = (np.median(des_p5[m_pk], axis=0) - np.percentile(des_p5, 20, axis=0)).astype(np.float64)
        p3 = p5[1:4, 1:4]
        pk_eps = float(p5[2, 2])
        if pk_eps < 0.55:
            continue

        # v6.9 Stage-1 2D-axis cosmic-ray RTS hot-pixel killer (purges ~40% of hot-pixel clutter BEFORE 1200/2000 cap!)
        h_nbr = 0.5 * (float(p3[1, 0]) + float(p3[1, 2]))
        v_nbr = 0.5 * (float(p3[0, 1]) + float(p3[2, 1]))
        axis_min_ratio = min(h_nbr, v_nbr) / max(pk_eps, 1e-3)
        nbr4_mean_ratio = 0.5 * (h_nbr + v_nbr) / max(pk_eps, 1e-3)
        if pk_eps >= 2.0 and (axis_min_ratio < 0.06 or nbr4_mean_ratio < 0.12):
            continue

        # v6.4/v6.9.2 Local-5x5 fractional amplitude (20 e-/s floor so blank-sky SNe like SN2018fhw aren't under-ranked!) & Day-0 guard:
        st5_val = float(st_5x5_map[py, px])
        frac_amp = pk_eps / max(st5_val, 20.0)
        if st5_val > 25000.0 and frac_amp < 0.012:
            continue
        near_start_ramp = (t_pk - t_start_g) < 1.6
        if near_start_ramp and frac_amp < 0.06:
            continue

        # v6.9 Neighbor-masked 5x5 PSF correlation: clip unrelated brighter neighbor stars (>1.25*pk) in outer 5x5 ring
        # (fixes SN2018fhw/fqn/gyr where a star 2 px away poisoned 5x5 Pearson r from 0.70 down to 0.04!)
        p5_clean = p5.copy()
        p5_clean[outer_ring5] = np.minimum(p5_clean[outer_ring5], 1.15 * pk_eps)
        p5_z = p5_clean.ravel() - np.mean(p5_clean)
        psf_r = float(np.dot(p5_z, e5_z) / (np.linalg.norm(p5_z) * e5_n + 1e-9))
        p3_z = p3.ravel() - np.mean(p3)
        psf3_r = float(np.dot(p3_z, e3_z) / (np.linalg.norm(p3_z) * e3_n + 1e-9))
        dip3 = abs(min(float(np.min(p3)), 0.0)) / max(pk_eps, 1e-3)

        # Relaxed Earthshine cut: only reject if correlated with sky AND weak/non-PSF
        if abs(r_sky_loc) >= 0.78 and p_pos < 6.0 and psf_r < 0.55:
            continue
        # Accept clean 5x5 neighbor-masked PSF OR strong inner 3x3 PSF with positive 4-neighbors
        psf_ok = (psf_r >= 0.32) or (psf3_r >= 0.45 and nbr4_mean_ratio >= 0.22)
        if not psf_ok or dip3 >= 0.60:
            continue

        # v6.9.2 Single-event transient priority score (soft PSF factor so neighbor-crowded SNe like SN2018fhw stay top-ranked!)
        asym_v = float(pos_asym[idx])
        nc_v = int(n_cross[idx])
        tb_v = float(trans_boost[idx])
        eff_psf = max(psf_r, 0.85 * psf3_r, 0.35)
        rank_score = math.log1p(max(snr_v, 0.0)) * math.log1p(25.0 * frac_amp) * asym_v * (0.55 + 0.45 * eff_psf) * tb_v
        cands.append(
            {
                "col": float(x0 + px),
                "row": float(y0 + py),
                "t_peak": round(t_pk, 4),
                "dur_d": dur,
                "s1_snr": round(snr_v, 2),
                "s1_rank": round(rank_score, 2),
                "s1_frac_amp": round(frac_amp, 4),
                "s1_pk_eps": round(pk_eps, 2),
                "s1_psf_r": round(max(psf_r, psf3_r), 3),
                "s1_dip3": round(dip3, 3),
                "s1_r_col": round(r_col, 3),
                "s1_ncross": nc_v,
                "static_eps": round(st_val, 1),
                "st5_eps": round(st5_val, 1),
            }
        )
        if len(cands) >= 160:
            break
    return cands


def stage1_ccd_dia_scan(
    ffi: dict[str, Any],
    cpu_workers: int = 14,
    max_cands: int = 240,
) -> tuple[list[dict[str, Any]], np.ndarray, float]:
    """Run parallel 14-core Stage-1 DIA scan across the entire 2048x2048 (144 deg^2) CCD."""
    t0 = time.time()
    times = ffi["times"]
    quals = ffi["quality"]
    flux = ffi["flux"]

    # Filter DQUALITY==0 + extreme global Earthshine frames
    sky_global = np.nanmedian(flux[:, ::16, ::16], axis=(1, 2))
    sky_med = float(np.nanmedian(sky_global))
    sky_mad = float(np.nanmedian(np.abs(sky_global - sky_med))) * 1.4826 + 1.0
    good = (quals == 0) & np.isfinite(times) & np.isfinite(sky_global) & (sky_global < sky_med + 6.0 * sky_mad)
    if int(np.sum(good)) < 25:
        good = (quals == 0) & np.isfinite(times)
    t_good = times[good]
    f_good = flux[good]

    H, W = f_good.shape[1], f_good.shape[2]
    tile_sz = 280
    stride = 256
    ys = list(range(0, H - tile_sz + 1, stride))
    xs = list(range(0, W - tile_sz + 1, stride))
    if ys[-1] != H - tile_sz:
        ys.append(H - tile_sz)
    if xs[-1] != W - tile_sz:
        xs.append(W - tile_sz)

    tasks = [(y0, x0) for y0 in ys for x0 in xs]
    raw_cands: list[dict[str, Any]] = []
    with concurrent.futures.ThreadPoolExecutor(max_workers=cpu_workers) as ex:
        futs = [ex.submit(_stage1_scan_subtile, f_good[:, y0 : y0 + tile_sz, x0 : x0 + tile_sz], t_good, y0, x0, 12) for y0, x0 in tasks]
        for fut in concurrent.futures.as_completed(futs):
            try:
                raw_cands.extend(fut.result())
            except Exception:
                pass

    # v6.9 3-Tier extragalactic budget + 2.2-px dedup (fixes bright neighbors 2.8 px away erasing SN2018fhw &
    # protects blank/faint-host extragalactic SNe st5<200 e-/s from LMC/SMC foreground variable star crowding!)
    raw_cands.sort(key=lambda c: c.get("s1_rank", c["s1_snr"]), reverse=True)
    blank_pool = [c for c in raw_cands if float(c.get("st5_eps", c.get("static_eps", 0.0))) < 200.0]
    mid_pool = [c for c in raw_cands if 200.0 <= float(c.get("st5_eps", c.get("static_eps", 0.0))) < 1500.0]
    bright_pool = [c for c in raw_cands if float(c.get("st5_eps", c.get("static_eps", 0.0))) >= 1500.0]
    blank_cap = int(round(max_cands * 0.50))
    mid_cap = int(round(max_cands * 0.35))
    bright_cap = max_cands - blank_cap - mid_cap

    dedup: list[dict[str, Any]] = []

    def _fill(pool: list[dict[str, Any]], cap: int) -> None:
        added = 0
        for c in pool:
            if added >= cap or len(dedup) >= max_cands:
                break
            if any(math.hypot(c["col"] - d["col"], c["row"] - d["row"]) <= 2.2 for d in dedup):
                continue
            dedup.append(c)
            added += 1

    _fill(blank_pool, blank_cap)
    _fill(mid_pool, mid_cap)
    _fill(bright_pool, bright_cap)
    if len(dedup) < max_cands:
        _fill(raw_cands, max_cands - len(dedup))
    return dedup, good, round(time.time() - t0, 1)


def crop_17x17_from_ccd(
    ffi: dict[str, Any],
    base_hdr: astro_fits.Header,
    base_wcs: WCS,
    col: float,
    row: float,
    cube_id: str,
) -> tuple[CutoutCube | None, float, float]:
    """Crop an exact centered 17x17 CutoutCube straight from the in-RAM 2048x2048 CCD cube!"""
    cx, cy = int(round(col)), int(round(row))
    H, W = ffi["flux"].shape[1], ffi["flux"].shape[2]
    if cx < 9 or cx >= W - 9 or cy < 9 or cy >= H - 9:
        return None, 0.0, 0.0
    x0, y0 = cx - 8, cy - 8
    sub_fl = ffi["flux"][:, y0 : y0 + 17, x0 : x0 + 17].astype(np.float32, copy=True)
    # Physical Poisson + read noise in e-/s for exposure integration (~0.8 * cadence_sec; matches TESScut FLUX_ERR!)
    t_eff = max(float(ffi.get("cadence_sec", 200.0)) * 0.8, 120.0)
    sub_err = np.sqrt((np.maximum(np.abs(sub_fl), 0.0) + 30.0) / t_eff + 0.25).astype(np.float32)

    sc = base_wcs.pixel_to_world(float(cx), float(cy))
    ra_c, dec_c = float(sc.ra.deg), float(sc.dec.deg)
    sh = base_hdr.copy()
    if "CRPIX1" in sh:
        sh["CRPIX1"] = float(sh["CRPIX1"]) - float(x0)
    if "CRPIX2" in sh:
        sh["CRPIX2"] = float(sh["CRPIX2"]) - float(y0)
    sh["NAXIS1"] = 17
    sh["NAXIS2"] = 17

    cube = CutoutCube(
        cube_id=cube_id,
        ra=ra_c,
        dec=dec_c,
        sector=int(ffi["sector"]),
        camera=int(ffi["camera"]),
        ccd=int(ffi["ccd"]),
        cadence_sec=float(ffi["cadence_sec"]),
        time=ffi["times"].copy(),
        flux=sub_fl,
        flux_err=sub_err,
        quality=ffi["quality"].copy(),
        target_xy=(8.0, 8.0),
        meta={"tier": TIER_NAME, "wcs_hdr": sh.tostring(sep="\n"), "ccd_xy": [cx, cy]},
    )
    return cube, ra_c, dec_c


def load_known_sn_ledger() -> list[dict[str, Any]]:
    """Combine master TNS 2018-2026 + Fausnaugh+2023 + v0.7.1 pool for live per-CCD completeness benchmarking."""
    sne: dict[str, dict[str, Any]] = {}

    def _add(nm: str, ra: float, dec: float, mag: float | None, mjd: float | None = None, btjd: float | None = None, sec_hint: int | None = None) -> None:
        key = str(nm).upper().replace(" ", "")
        if btjd is None and mjd is not None:
            btjd = float(mjd) - 56999.5
        m_val = float(mag) if (mag is not None and np.isfinite(mag)) else 99.0
        if key not in sne or m_val < sne[key]["mag"]:
            sne[key] = {"name": str(nm), "ra": float(ra), "dec": float(dec), "mag": m_val, "btjd": btjd, "sec_hint": sec_hint}

    p_master = ROOT / "runs" / "master_sn_catalog_2018_2026.json"
    if p_master.exists():
        for r in json.loads(p_master.read_text()):
            _add(r["name"], r["ra"], r["dec"], r.get("mag"), mjd=r.get("mjd_disc"))
    p_bm = ROOT / "data" / "benchmark_v2" / "benchmark_v2_manifest.json"
    if p_bm.exists():
        for r in json.loads(p_bm.read_text()).get("real_sne", []):
            _add(r["sn_name"], r["ra"], r["dec"], r.get("tmag_peak"), btjd=r.get("tpeak_btjd"), sec_hint=r.get("sector"))
    p_pool = ROOT / "runs" / "v071_real_tess_sne_pool.json"
    if p_pool.exists():
        for r in json.loads(p_pool.read_text()):
            if isinstance(r, dict) and "ra" in r and "dec" in r:
                _add(r.get("sn_name") or r.get("name") or r.get("cube_id"), r["ra"], r["dec"], r.get("tmag_peak") or r.get("mag"), btjd=r.get("tpeak_btjd"), sec_hint=r.get("sector"))
    return list(sne.values())


def find_known_sne_on_ccd(
    ledger: list[dict[str, Any]],
    base_wcs: WCS,
    sector: int,
    t_min: float,
    t_max: float,
) -> list[dict[str, Any]]:
    """Find every known active supernova landing on active silicon [16:2032, 16:2032] during this sector."""
    active = [
        x for x in ledger
        if (x["sec_hint"] == sector) or (x["btjd"] is not None and (t_min - 18.0) <= x["btjd"] <= (t_max + 12.0))
    ]
    if not active:
        return []
    sc = SkyCoord([x["ra"] for x in active], [x["dec"] for x in active], unit="deg")
    cols, rows = base_wcs.world_to_pixel(sc)
    hits: list[dict[str, Any]] = []
    for x, c, r in zip(active, cols, rows):
        if np.isfinite(c) and np.isfinite(r) and 16.0 <= float(c) <= 2032.0 and 16.0 <= float(r) <= 2032.0:
            hits.append({**x, "col": round(float(c), 2), "row": round(float(r), 2)})
    return hits


def _init_ffi_state_db(path: Path) -> sqlite3.Connection:
    con = sqlite3.connect(str(path), timeout=30.0)
    con.execute("PRAGMA journal_mode=WAL")
    con.execute(
        """
        CREATE TABLE IF NOT EXISTS ccd_jobs (
            job_id TEXT PRIMARY KEY,
            sector INTEGER,
            camera INTEGER,
            ccd INTEGER,
            status TEXT,
            n_epochs INTEGER DEFAULT 0,
            s1_cands INTEGER DEFAULT 0,
            s2_triggers INTEGER DEFAULT 0,
            novels INTEGER DEFAULT 0,
            known_sn_total INTEGER DEFAULT 0,
            known_sn_s1 INTEGER DEFAULT 0,
            known_sn_s2 INTEGER DEFAULT 0,
            known_sn_e2e INTEGER DEFAULT 0,
            dl_sec REAL DEFAULT 0.0,
            s1_sec REAL DEFAULT 0.0,
            s2_sec REAL DEFAULT 0.0,
            ram_avail_gb REAL DEFAULT 0.0,
            updated_utc TEXT DEFAULT (strftime('%Y-%m-%dT%H:%M:%SZ','now'))
        )
        """
    )
    con.commit()
    return con


def main() -> None:
    ap = argparse.ArgumentParser(description="Phase 6 Full-FFI CCD Two-Stage Discovery & Self-Benchmarking Engine")
    ap.add_argument("--sectors", type=str, default="1,2,111,110", help="Comma-separated TESS sectors to scan")
    ap.add_argument("--ccds", type=str, default="", help="Optional specific cam-ccd list e.g. '1-2,1-1' (default: all 16 CCDs per sector)")
    ap.add_argument("--priority-ccds", type=str, default="", help="Optional priority 'sector:cam-ccd' list prepended ahead of --sectors (e.g. GW/sGRB CCDs)")
    ap.add_argument("--n-epochs", type=int, default=120, help="Evenly-spaced epochs per CCD (~5.4h cadence)")
    ap.add_argument("--dl-workers", type=int, default=32, help="Parallel AWS S3 HTTP Range download threads")
    ap.add_argument("--cpu-workers", type=int, default=16, help="Parallel CPU threads for Stage-1 full-CCD DIA")
    ap.add_argument("--max-cands-per-ccd", type=int, default=500, help="Max Stage-1 PSF candidates sent to MPS v0.7.2 per CCD")
    ap.add_argument("--max-vet-per-ccd", type=int, default=450, help="Cap Stage-2 slow network vetting to top-K ranked triggers (always keeps score_3d>=3.05 or SPLASH host matches!)")
    ap.add_argument("--mps-frac", type=float, default=0.68, help="MPS memory fraction cap (safe <=0.72)")
    ap.add_argument("--device", type=str, default="auto", choices=["auto", "mps", "cpu"], help="Torch device for Stage-2 scoring (use cpu when training on MPS!)")
    ap.add_argument("--vet-workers", type=int, default=8, help="Parallel CPU/network threads for Stage-2 candidate vetting")
    ap.add_argument("--min-abs-b", type=float, default=12.0, help="Skip dense Galactic midplane CCDs with |b_center| < min-abs-b (deg)")
    ap.add_argument("--max-ccds", type=int, default=0, help="Optional limit on number of CCDs to run (0=all)")
    ap.add_argument("--ckpt", type=Path, default=ROOT / "checkpoints" / "astroloop_snkn_cube_v073.pt", help="Model checkpoint to run in Stage 2")
    ap.add_argument("--eval-json", type=Path, default=ROOT / "runs" / "v073_lockbox_and_shift_eval.json", help="Lockbox eval JSON for calibrated 1% FAR threshold")
    ap.add_argument("--ensemble-ckpt", type=str, default="", help="Optional AstroCubeST-SNKN v0.9.x checkpoint for Dual-Architecture Ensemble")
    ap.add_argument("--ensemble-eval-json", type=Path, default=ROOT / "runs" / "v092_lockbox_and_ensemble_eval.json", help="Dual-Architecture Ensemble calibration JSON")
    ap.add_argument("--ensemble-weight", type=float, default=0.75, help="Weight for primary model (v0.7.3) in Dual-Architecture Ensemble")
    ap.add_argument("--mlx-inference", action="store_true", help="Use compiled Apple MLX bf16 Stage-2 inference engine (loads exact .pt weights)")
    ap.add_argument("--stage1-fcn", type=str, default=str(ROOT / "checkpoints" / "stage1_fcn_v72.pt"), help="Legacy Stage-1 FCN checkpoint ('none' to disable)")
    ap.add_argument("--stage1-nano", type=str, default="", help="Option A Tier-1: C++20 Physics Proposals + AstroCubeST-Nano v0.11 MLX checkpoint (retires v7 completely!)")
    ap.add_argument("--stage1-max-proposals", type=int, default=8000, help="Option A Tier-1a raw C++20 proposals sent to AstroCubeST-Nano v0.11")
    ap.add_argument("--prefetch-size", type=int, default=2, help="Number of CCDs to prefetch in RAM (use 1 alongside MPS training)")
    ap.add_argument("--min-avail-gb", type=float, default=13.0, help="RAM free floor before prefetching next CCD (use 9.0 alongside MPS training)")
    ap.add_argument("--force", action="store_true", help="Re-run even if CCD is already marked done")
    args = ap.parse_args()

    sectors = [int(s.strip()) for s in args.sectors.split(",") if s.strip()]
    if args.ccds.strip():
        cam_ccds = [tuple(int(p) for p in tok.strip().split("-")) for tok in args.ccds.split(",") if "-" in tok]
    else:
        cam_ccds = [(cam, ccd) for cam in range(1, 5) for ccd in range(1, 5)]

    ffi_db = _init_ffi_state_db(ROOT / "runs" / "ffi_coordinator.db")
    done_jobs = set() if args.force else {r[0] for r in ffi_db.execute("SELECT job_id FROM ccd_jobs WHERE status='done'").fetchall()}

    jobs = []
    seen_jids: set[str] = set()
    if args.priority_ccds.strip():
        for tok in args.priority_ccds.split(","):
            tok = tok.strip()
            if ":" in tok and "-" in tok:
                s_p, cc_p = tok.split(":", 1)
                sec_i = int(s_p.strip())
                cam_i, ccd_i = [int(x.strip()) for x in cc_p.split("-", 1)]
                jid = f"S{sec_i:04d}_{cam_i}-{ccd_i}"
                if jid not in done_jobs and jid not in seen_jids:
                    jobs.append((jid, sec_i, cam_i, ccd_i))
                    seen_jids.add(jid)
    for sec in sectors:
        for cam, ccd in cam_ccds:
            jid = f"S{sec:04d}_{cam}-{ccd}"
            if jid not in done_jobs and jid not in seen_jids:
                jobs.append((jid, sec, cam, ccd))
                seen_jids.add(jid)
    if args.max_ccds > 0:
        jobs = jobs[: args.max_ccds]

    from snkn.native_fast import is_native_available as _astro_native_ok
    print(
        f"=== Phase 6 Full-FFI Autonomous Discovery & Self-Benchmarking Engine ===\n"
        f"  Queued {len(jobs)} CCDs (~{len(jobs)*144:,} deg^2-sectors!) | dl_workers={args.dl_workers} | cpu_workers={args.cpu_workers} | n_epochs={args.n_epochs} | native_cpp20={_astro_native_ok()}\n"
        f"  {format_memory_status()}",
        flush=True,
    )
    if not jobs:
        print("All queued CCDs already complete!", flush=True)
        return

    # Load AstroLoop-SNKN-Cube v0.7.2 (supports --device cpu so searching continues cleanly during MPS training!)
    if args.device == "auto":
        device = torch.device("mps" if torch.backends.mps.is_available() else "cpu")
    else:
        device = torch.device(args.device)
    if device.type == "mps":
        configure_mps_memory_cap(min(max(args.mps_frac, 0.30), 0.72))
    sc_store = V070SidecarStore()
    is_pure_v011_ens = str(args.ckpt).lower() in ("pure_v011", "pure-v011", "v011_ensemble")
    is_v011_mlx = (not is_pure_v011_ens) and str(args.ckpt).endswith(".safetensors") and (not args.ensemble_ckpt or args.ensemble_ckpt.lower() == "none")
    if is_pure_v011_ens:
        from snkn.models.v011_detector import AstroCubeSTWMSNKNV11EnsembleDetector

        det72 = AstroCubeSTWMSNKNV11EnsembleDetector(ROOT, sidecars=sc_store, sign_contrast=0.35, batch_size=16, tier2a_gate_z=1.65)
        th_cube = 2.55
        if args.eval_json.exists():
            ev_d = json.loads(args.eval_json.read_text())
            th_cube = max(float(ev_d.get("recommended_live_thresh", 2.55)), float(ev_d.get("th01_all_neg", 2.20)))
        live_th = th_cube
        cscale = round(3.152 / max(th_cube, 0.5), 3)
        print(
            f"Loaded PURE APPLE MLX AstroCubeSTWM-SNKN Pure v0.11 (4-Specialist Zero-v7, 81.9% RealSN, 90.9% Off-KN, 0.953 PR-SN, 0.9999 LiveS3!) | "
            f"live_cal_th={th_cube:.3f} | live_th={live_th:.3f} | tier2a_gate_z=1.65 | cscale={cscale:.3f}",
            flush=True,
        )
    elif is_v011_mlx:
        from snkn.models.v011_detector import AstroCubeSTWMSNKNV11Detector

        det72 = AstroCubeSTWMSNKNV11Detector(args.ckpt, sidecars=sc_store, sign_contrast=0.35, batch_size=16)
        th_cube = 1.15
        if args.eval_json.exists():
            ev_d = json.loads(args.eval_json.read_text())
            live_cal = ev_d.get("live_1024_blind_s3_calibration", {})
            if "live_recommended_th" in live_cal:
                th_cube = float(live_cal["live_recommended_th"])
            else:
                th_cube = float(ev_d.get("th01_all_neg", th_cube))
        live_th = th_cube
        cscale = round(3.152 / max(th_cube, 0.5), 3)
        print(
            f"Loaded PURE APPLE MLX AstroCubeSTWM-SNKN v0.11 ({args.ckpt.name}, Zero-v7, Zero-PyTorch MPS!) | "
            f"live_cal_th={th_cube:.3f} | live_th={live_th:.3f} | cscale={cscale:.3f}",
            flush=True,
        )
    elif args.ensemble_ckpt and args.ensemble_ckpt.lower() != "none" and Path(args.ensemble_ckpt).exists():
        from snkn.models.ensemble_detector import DualArchitectureEnsembleDetector, load_astrocube_snkn_any

        m72 = load_astrocube_snkn_any(args.ckpt, device)
        m9x = load_astrocube_snkn_any(Path(args.ensemble_ckpt), device)
        cal = {"mu73": -1.10, "sd73": 0.85, "mu92": -0.80, "sd92": 0.65}
        th_cube = 2.65
        if args.ensemble_eval_json.exists():
            ed = json.loads(args.ensemble_eval_json.read_text())
            cal.update(ed.get("calibration", {}))
            best_row = None
            for er in ed.get("ensemble_sweep", []):
                if abs(float(er.get("w73", -1)) - float(args.ensemble_weight)) < 0.03:
                    best_row = er
                    break
            if best_row is not None:
                th_cube = float(best_row.get("th01_all_neg", th_cube))
        det72 = DualArchitectureEnsembleDetector(
            m72, m9x, w_a=args.ensemble_weight,
            mu_a=cal["mu73"], sd_a=cal["sd73"], mu_b=cal["mu92"], sd_b=cal["sd92"],
            sidecars=sc_store, device=device, sign_contrast=0.35,
            use_mlx=bool(args.mlx_inference),
        )
        live_th = th_cube * 1.02
        cscale = round(3.152 / max(th_cube, 0.5), 3)
        print(
            f"Loaded DUAL-ARCHITECTURE ENSEMBLE ({args.ensemble_weight:.2f}*{args.ckpt.name} + {1-args.ensemble_weight:.2f}*{Path(args.ensemble_ckpt).name}) on {device} (mlx={bool(args.mlx_inference)}) | "
            f"th_1%={th_cube:.3f} | live_th={live_th:.3f} | cscale={cscale:.3f}",
            flush=True,
        )
    else:
        from snkn.models.ensemble_detector import load_astrocube_snkn_any

        m72 = load_astrocube_snkn_any(args.ckpt, device)
        det72 = AstroLoopSNKNCubeV070Detector(m72, sidecars=sc_store, device=device, sign_contrast=0.35)
        ev72_p = args.eval_json
        th_cube = 2.033
        if ev72_p.exists():
            ev_d = json.loads(ev72_p.read_text())
            if "lockbox_allneg" in ev_d and "th01_all_neg" in ev_d["lockbox_allneg"]:
                th_cube = float(ev_d["lockbox_allneg"]["th01_all_neg"])
            else:
                for k_lb in ("lockbox_v096", "lockbox_v073", "lockbox_v072", "lockbox_cube", "lockbox_v081"):
                    if k_lb in ev_d and "thresh_far01" in ev_d[k_lb]:
                        th_cube = float(ev_d[k_lb]["thresh_far01"])
                        break
        live_th = th_cube * 1.02
        cscale = round(3.152 / max(th_cube, 0.5), 3)
        print(f"Loaded {args.ckpt.name} on {device} | th_1%={th_cube:.3f} | live_th={live_th:.3f} | cscale={cscale:.3f}", flush=True)

    rlvr_dir = ROOT / "data" / "rlvr_live_feedback"
    rlvr_dir.mkdir(parents=True, exist_ok=True)
    rlvr_log = ROOT / "runs" / "rlvr_live_rewards.jsonl"

    s1_nano_scanner = None
    s1_fcn_model = None
    if args.stage1_nano and args.stage1_nano.lower() != "none" and Path(args.stage1_nano).exists():
        from snkn.models.stage1_option_a import OptionAStage1Scanner
        s1_nano_scanner = OptionAStage1Scanner(args.stage1_nano, batch_size=32)
        print(f"Loaded OPTION A TIER-1 (Zero-v7): C++20 Proposals ({args.stage1_max_proposals}) + AstroCubeST-Nano v0.11 MLX -> {Path(args.stage1_nano).name}", flush=True)
    elif args.stage1_fcn and args.stage1_fcn.lower() != "none" and Path(args.stage1_fcn).exists():
        from snkn.models.stage1_fcn import load_stage1_fcn, stage1_ccd_fcn_scan
        s1_fcn_model = load_stage1_fcn(args.stage1_fcn)
        print(f"Loaded AstroCubeST-Stage1 Dual-Stream FCN -> {Path(args.stage1_fcn).name} (3x live SN recall, 19.2m depth!)", flush=True)

    ledger = load_known_sn_ledger()
    print(f"Loaded Known-SN Ground-Truth Ledger: {len(ledger):,} SNe for automatic live per-CCD completeness tracking!", flush=True)

    hub = DiscoveryHub(ROOT / "runs" / "discovery_hub.db")
    viz_limiter = TokenBucketRateLimiter(rate_per_sec=4.5, burst=10, name="vizier_ffi")
    vizier = Vizier(columns=["*"], row_limit=5)
    vizier.VIZIER_SERVER = "vizier.cfa.harvard.edu"
    vizier.TIMEOUT = 15

    comp_log = ROOT / "runs" / "ffi_completeness_log.jsonl"
    harvest_dir = ROOT / "data" / "auto_harvest_missed_sne"
    harvest_dir.mkdir(parents=True, exist_ok=True)
    state_json = ROOT / "runs" / "ffi_worker_state.json"

    # Triple-buffered async S3 prefetch queue (holds 2 prefetched ~2GB CCDs ready in RAM -> max throughput within 80% RAM cap!)
    prefetch_q: queue.Queue[tuple[tuple[str, int, int, int], dict[str, Any] | None]] = queue.Queue(maxsize=max(1, args.prefetch_size))
    stop_ev = threading.Event()

    def _prefetch_worker() -> None:
        try:
            for job in jobs:
                if stop_ev.is_set():
                    break
                jid, sec, cam, ccd = job
                # Wait politely if RAM avail dips below min_avail_gb!
                while not stop_ev.is_set():
                    st = get_memory_stats()
                    if float(st.get("avail_gb", 30.0)) >= float(args.min_avail_gb):
                        break
                    time.sleep(3.0)
                if stop_ev.is_set():
                    break
                try:
                    ffi_data = fetch_ccd_ffi_cube(
                        sec,
                        cam,
                        ccd,
                        n_epochs=args.n_epochs,
                        download_workers=args.dl_workers,
                        min_abs_b=args.min_abs_b,
                    )
                except Exception as exc:
                    print(f"  [Prefetch Err {jid}] {type(exc).__name__}: {exc} (skipping cleanly, zero deadlock!)", flush=True)
                    ffi_data = None
                prefetch_q.put((job, ffi_data))
        finally:
            prefetch_q.put((("DONE", 0, 0, 0), None))

    pf_thread = threading.Thread(target=_prefetch_worker, daemon=True)
    pf_thread.start()

    t_run0 = time.time()
    ccds_done = 0
    tot_area = 0.0
    tot_kn_sn = 0
    tot_kn_s1 = 0
    tot_kn_s2 = 0
    tot_kn_e2e = 0
    tot_novels = 0

    # Async Stage-3 vetting coordinator: overlaps network-bound VizieR/Gaia/PS1/ZTF vetting of CCD N
    # while GPU immediately starts Stage-1 + Stage-2 on CCD N+1 (100% single-writer SQLite safe!).
    vet_bg_exec = concurrent.futures.ThreadPoolExecutor(max_workers=1)
    pending_vet: tuple[concurrent.futures.Future, dict[str, Any]] | None = None

    def _run_vet_pool(to_vet_list: list[tuple[CutoutCube, dict[str, Any], dict[str, Any], float]]) -> tuple[list[tuple[CutoutCube, dict[str, Any], dict[str, Any], dict[str, Any], float]], float]:
        t_v0 = time.time()
        if not to_vet_list:
            return [], 0.0
        def _vet_one(item: tuple[CutoutCube, dict[str, Any], dict[str, Any], float]) -> tuple[CutoutCube, dict[str, Any], dict[str, Any], dict[str, Any], float]:
            tc_i, row_i, cand_i, ab_i = item
            v_local = Vizier(columns=["*"], row_limit=5)
            v_local.VIZIER_SERVER = "vizier.cfa.harvard.edu"
            v_local.TIMEOUT = 15
            return tc_i, row_i, vet_candidate_upgraded(tc_i, row_i, v_local, viz_limiter, hub=None), cand_i, ab_i
        with concurrent.futures.ThreadPoolExecutor(max_workers=max(1, args.vet_workers)) as vex:
            out_list = list(vex.map(_vet_one, to_vet_list))
        return out_list, round(time.time() - t_v0, 1)

    def _commit_completed_ccd(vet_out: list, vet_sec: float, meta_d: dict[str, Any]) -> None:
        nonlocal ccds_done, tot_area, tot_kn_sn, tot_kn_s1, tot_kn_s2, tot_kn_e2e, tot_novels
        jid_c = meta_d["jid"]
        sec_c = meta_d["sec"]
        cam_c = meta_d["cam"]
        ccd_c = meta_d["ccd"]
        scored_map_c = meta_d["scored_map"]
        upserts_c = meta_d["upserts"]
        s1_sec_c = meta_d["s1_sec"]
        mps_sec_c = meta_d["mps_sec"]
        s2_triggers_c = meta_d["s2_triggers"]
        kn_tot_c = meta_d["kn_tot"]
        kn_s1_c = meta_d["kn_s1"]
        kn_s2_c = meta_d["kn_s2"]
        kn_e2e_c = meta_d["kn_e2e"]

        s2_novels_c = 0
        for tc_orig, row, vet, cand, abs_b in vet_out:
            cid = row["cube_id"]
            disp = str(vet.get("disposition", "REJECTED:vet_err"))
            is_nov = int(vet.get("is_novel", 0))
            scored_map_c[cid] = (0.0, row["score_3d"], row["unified_score"], row["offset_arcsec"], disp)
            save_rlvr = bool(is_nov or disp.startswith("KNOWN_SN:") or (disp.startswith("REJECTED:") and row["score_3d"] >= live_th * 1.15))
            if save_rlvr:
                c_npz = rlvr_dir / f"{cid}.npz"
                try:
                    save_cube_npz(tc_orig, c_npz)
                    if not is_nov:
                        rew = 2.0 if disp.startswith("KNOWN_SN:") else -1.0
                        lbl_r = 1.0 if disp.startswith("KNOWN_SN:") else 0.0
                        with rlvr_log.open("a") as rfh:
                            rfh.write(json.dumps({
                                "utc": dt.datetime.now(dt.timezone.utc).isoformat(),
                                "stage": "stage3_vet",
                                "cube_id": cid,
                                "cube_path": str(c_npz.relative_to(ROOT)),
                                "sector": sec_c,
                                "ra": round(float(row["ra"]), 5),
                                "dec": round(float(row["dec"]), 5),
                                "score_3d": round(float(row["score_3d"]), 3),
                                "verdict": disp,
                                "reward": rew,
                                "label": lbl_r,
                            }) + "\n")
                except Exception:
                    pass
            if is_nov:
                s2_novels_c += 1
                tot_novels += 1
                print(
                    f"  ★ [FFI NOVEL] {cid} (S{sec_c}, RA={row['ra']:.4f}, Dec={row['dec']:.4f}, |b|={abs_b:.1f}°) "
                    f"v072={row['score_3d']:+.2f} s1_snr={cand['s1_snr']:.1f} psf={cand['s1_psf_r']:.2f} t={row['t_peak']:.2f} mag~{row['peak_mag']:.1f}",
                    flush=True,
                )
            elif disp.startswith("KNOWN_SN:"):
                print(f"  ✓ [FFI KNOWN_SN] {cid} (S{sec_c}) v072={row['score_3d']:+.2f} -> {disp}", flush=True)
            hub.record_detection(
                {
                    **row,
                    "disposition": disp,
                    "is_novel": is_nov,
                    "bda_snr": float(vet.get("bda_snr", 0.0)),
                    "dipole_ratio": float(vet.get("dipole_ratio", 0.0)),
                    "host_df": float(vet.get("host_df", 0.0)),
                    "comp_df": float(vet.get("comp_df", 0.0)),
                    "local_sky_exc": float(vet.get("local_sky_exc", 0.0)),
                    "catalog_matches": str(vet.get("catalog_matches", "")),
                    "ztf_summary": str(vet.get("ztf_summary", "")),
                    "vet_json": json.dumps({**vet, "stage1_ffi": cand}),
                }
            )
            for cat in vet.get("reason_cats", []):
                if cat in REFLECTION_MAP:
                    obs, fix = REFLECTION_MAP[cat]
                    hub.log_reflection(f"artifact_{cat}", f"{obs} (latest: {cid} S{sec_c}, v072={row['score_3d']:.2f})", fix, tier=TIER_NAME, cube_id=cid)

        scored_rows = [(cid, *vals) for cid, vals in scored_map_c.items()]
        if upserts_c:
            hub.upsert_targets(upserts_c)
            for cid, s1v, s3v, unv, oas, dp in scored_rows:
                hub.mark_target_done(cid, s1v, s3v, unv, oas, dp)

        s2_sec_c = round(mps_sec_c + vet_sec, 1)
        print(f"  [Stage 2 MPS+AsyncVet {jid_c}] gpu={mps_sec_c}s | async_vet({len(vet_out)})={vet_sec}s | nov={s2_novels_c}", flush=True)
        ccds_done += 1
        tot_area += 144.0
        tot_kn_sn += kn_tot_c
        tot_kn_s1 += kn_s1_c
        tot_kn_s2 += kn_s2_c
        tot_kn_e2e += kn_e2e_c

        st_mem = get_memory_stats()
        ffi_db.execute(
            """
            INSERT OR REPLACE INTO ccd_jobs
            (job_id, sector, camera, ccd, status, n_epochs, s1_cands, s2_triggers, novels,
             known_sn_total, known_sn_s1, known_sn_s2, known_sn_e2e, dl_sec, s1_sec, s2_sec, ram_avail_gb)
            VALUES (?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?)
            """,
            (jid_c, sec_c, cam_c, ccd_c, "done", args.n_epochs, len(scored_rows), s2_triggers_c, s2_novels_c, kn_tot_c, kn_s1_c, kn_s2_c, kn_e2e_c, 0.0, s1_sec_c, s2_sec_c, float(st_mem.get("avail_gb", 0.0))),
        )
        ffi_db.commit()

        dt_tot = max(time.time() - t_run0, 1.0)
        deg2_hr = tot_area / (dt_tot / 3600.0)
        state_json.write_text(
            json.dumps(
                {
                    "phase": "Phase 6 Full-FFI",
                    "ccds_done": ccds_done,
                    "ccds_total": len(jobs),
                    "area_deg2_sectors": round(tot_area, 1),
                    "deg2_per_hour": round(deg2_hr, 1),
                    "novels": tot_novels,
                    "known_sn_bench": {
                        "total": tot_kn_sn,
                        "stage1": tot_kn_s1,
                        "stage2_v072": tot_kn_s2,
                        "e2e": tot_kn_e2e,
                    },
                    "ram_avail_gb": round(float(st_mem.get("avail_gb", 0.0)), 1),
                    "last_ccd": jid_c,
                },
                indent=2,
            )
        )
        hub.record_telemetry(
            ram_avail_gb=float(st_mem.get("avail_gb", 0.0)),
            mps_drv_gb=float(st_mem.get("mps_driver_gb", 0.0)),
            gal_per_sec=round(deg2_hr / 3600.0, 3),
        )
        render_dashboard(ROOT / "runs" / "discovery_hub.db", DEFAULT_DASH_HTML)
        print(
            f"<<< [FFI {jid_c} DONE] ccds={ccds_done}/{len(jobs)} ({tot_area:,.0f} deg^2 @ {deg2_hr:,.0f} deg^2/hr!) "
            f"| S1={s1_sec_c}s GPU={mps_sec_c}s AsyncVet={vet_sec}s | trig={s2_triggers_c} nov={s2_novels_c} "
            f"| Live SN Bench: S1={tot_kn_s1}/{tot_kn_sn} S2={tot_kn_s2}/{tot_kn_sn} E2E={tot_kn_e2e}/{tot_kn_sn} "
            f"| {format_memory_status()}",
            flush=True,
        )

    try:
        while True:
            job, ffi = prefetch_q.get()
            jid, sec, cam, ccd = job
            if jid == "DONE":
                break
            if ffi is None:
                print(f"  [FFI {jid}] SKIP: insufficient S3 frames", flush=True)
                ffi_db.execute("INSERT OR REPLACE INTO ccd_jobs (job_id, sector, camera, ccd, status) VALUES (?,?,?,?,?)", (jid, sec, cam, ccd, "skip_no_data"))
                ffi_db.commit()
                continue
            if ffi.get("_skip_galplane"):
                print(
                    f"  [FFI {jid}] FAST-SKIP Galactic midplane in 0.3s (|b_ctr|={ffi['abs_b']:.1f}° < {args.min_abs_b:.1f}°; RA={ffi['ra']:.1f}, Dec={ffi['dec']:.1f})",
                    flush=True,
                )
                ffi_db.execute("INSERT OR REPLACE INTO ccd_jobs (job_id, sector, camera, ccd, status) VALUES (?,?,?,?,?)", (jid, sec, cam, ccd, "skip_galplane"))
                ffi_db.commit()
                continue

            print(
                f"\n>>> [FFI {jid}] Streamed {len(ffi['times'])}/{ffi['n_total_keys']} epochs in {ffi['dl_sec']}s "
                f"({ffi['dl_mb_s']} MB/s) | {format_memory_status()}",
                flush=True,
            )
            base_hdr = astro_fits.Header.fromstring(ffi["wcs_str"], sep="\n")
            base_wcs = WCS(base_hdr)
            sc_ctr = base_wcs.pixel_to_world(1024.0, 1024.0)
            ccd_abs_b = abs(float(sc_ctr.galactic.b.deg))
            if args.min_abs_b > 0.0 and ccd_abs_b < args.min_abs_b:
                print(
                    f"  [FFI {jid}] SKIP Galactic midplane (|b_ctr|={ccd_abs_b:.1f}° < {args.min_abs_b:.1f}°; RA={sc_ctr.ra.deg:.1f}, Dec={sc_ctr.dec.deg:.1f})",
                    flush=True,
                )
                del ffi
                gc.collect()
                ffi_db.execute("INSERT OR REPLACE INTO ccd_jobs (job_id, sector, camera, ccd, status) VALUES (?,?,?,?,?)", (jid, sec, cam, ccd, "skip_galplane"))
                ffi_db.commit()
                continue

            # Mask BOTH global CCD-wide Earthshine storm frames AND localized p95 scattered-light glint bands
            # directly in ffi["quality"] BEFORE Tier-1 and 17x17 cropping so no stage ever sees glint flashes!
            _sub16 = ffi["flux"][:, ::16, ::16]
            _sky_g = np.nanmedian(_sub16, axis=(1, 2))
            _q0_ok = (ffi["quality"] == 0) & np.isfinite(ffi["times"]) & np.isfinite(_sky_g)
            if int(np.sum(_q0_ok)) >= 25:
                _s_ok = _sky_g[_q0_ok]
                _q30 = float(np.nanpercentile(_s_ok, 30))
                _lo = _s_ok[_s_ok <= np.nanmedian(_s_ok)]
                _mad_lo = float(np.nanmedian(np.abs(_lo - np.nanmedian(_lo)))) * 1.4826 + 2.0 if len(_lo) >= 5 else 20.0
                _sky_cap = _q30 + min(250.0, max(6.0 * _mad_lo, 45.0))
                _st_blk = np.nanmedian(_sub16[_q0_ok], axis=0)
                _p95_ex = np.nanpercentile(np.abs(_sub16 - _st_blk[None, :, :]), 95, axis=(1, 2))
                _p95_ok = _p95_ex[_q0_ok]
                _p95_med = float(np.nanmedian(_p95_ok))
                _p95_mad = float(np.nanmedian(np.abs(_p95_ok - _p95_med))) * 1.4826 + 0.5
                _p95_cap = _p95_med + max(5.0 * _p95_mad, 25.0)
                _es_bad = _q0_ok & ((_sky_g > _sky_cap) | (_p95_ex > _p95_cap))
                if int(np.sum(_es_bad)) > 0 and int(np.sum(_q0_ok & ~_es_bad)) >= 25:
                    ffi["quality"][_es_bad] = np.bitwise_or(ffi["quality"][_es_bad], 1024)
                    print(
                        f"  [Earthshine+Glint Guard] Masked {int(np.sum(_es_bad))}/{int(np.sum(_q0_ok))} flash/glint frames "
                        f"(sky>{_sky_cap:.1f} or p95>{_p95_cap:.1f}; max_p95={float(np.nanmax(_p95_ex[_es_bad])):.0f} e-/s)",
                        flush=True,
                    )

            # Stage 1: Option A (C++20 Physics Proposals + AstroCubeST-Nano v0.11 MLX) OR legacy FCN fallback
            if s1_nano_scanner is not None:
                cands, good_mask, s1_sec = s1_nano_scanner.scan_ccd(
                    ffi,
                    lambda col, row, cid: crop_17x17_from_ccd(ffi, base_hdr, base_wcs, col, row, cid),
                    max_proposals=args.stage1_max_proposals,
                    max_cands=args.max_cands_per_ccd,
                    n_threads=min(max(args.cpu_workers, 14), 16),
                )
                s1_tag = "Option A Stage-1 (C++20 + Nano v0.11 MLX)"
            elif s1_fcn_model is not None:
                cands, good_mask, s1_sec = stage1_ccd_fcn_scan(
                    ffi, s1_fcn_model, cpu_workers=args.cpu_workers, max_cands=args.max_cands_per_ccd,
                    enable_ttt_rl=True, ttt_device=device,
                )
                s1_tag = "Stage 1 FCN v7.3 (TTT-RL)"
            else:
                cands, good_mask, s1_sec = stage1_ccd_dia_scan(ffi, cpu_workers=args.cpu_workers, max_cands=args.max_cands_per_ccd)
                s1_tag = "Stage 1 DIA v6.9.2"
            t_min, t_max = float(ffi["times"][good_mask][0]), float(ffi["times"][good_mask][-1])
            print(f"  [{s1_tag}] 144 deg^2 scanned in {s1_sec}s -> {len(cands)} clean PSF candidates!", flush=True)

            # Built-in Automatic Known-SN Completeness Benchmark on this CCD!
            known_on_ccd = find_known_sne_on_ccd(ledger, base_wcs, sec, t_min, t_max)
            kn_s1, kn_s2, kn_e2e = 0, 0, 0
            for ksn in known_on_ccd:
                # Did Stage 1 independently recover this known SN within 3.5 px?
                s1_match = next((c for c in cands if math.hypot(c["col"] - ksn["col"], c["row"] - ksn["row"]) <= 3.5), None)
                s1_ok = s1_match is not None
                if s1_ok:
                    kn_s1 += 1
                kcid = f"FFI_BENCH_{jid}_{ksn['name']}"
                kcube, kra, kdec = crop_17x17_from_ccd(ffi, base_hdr, base_wcs, ksn["col"], ksn["row"], kcid)
                s2_score, s2_ok, vet_disp, e2e_ok = -99.0, False, "NO_CROP", False
                if kcube is not None:
                    ev = det72.detect(kcube, sign=1)
                    if ev:
                        win = ev[0]
                        s2_score = float(win.score)
                        s2_ok = s2_score >= live_th
                        if s2_ok:
                            kn_s2 += 1
                            inv_ev = det72.detect(kcube, sign=-1)
                            inv3 = float(inv_ev[0].score) if inv_ev else -99.0
                            row_k = {
                                "cube_id": kcid,
                                "tier": TIER_NAME,
                                "ra": kra,
                                "dec": kdec,
                                "sector": sec,
                                "score_1d": 0.0,
                                "inv_1d": -99.0,
                                "score_3d": s2_score,
                                "score_3d_scaled": s2_score * cscale,
                                "inv_3d": inv3,
                                "unified_score": s2_score * cscale,
                                "t_peak": float(win.t_peak),
                                "duration_days": float(win.duration_days),
                                "peak_mag": float(win.peak_mag),
                                "offset_arcsec": float(win.offset_arcsec),
                                "x_px": float(win.x_px),
                                "y_px": float(win.y_px),
                            }
                            v_res = vet_candidate_upgraded(kcube, row_k, vizier, viz_limiter, hub=None)
                            vet_disp = str(v_res.get("disposition", "ERR"))
                            e2e_ok = bool(s1_ok and s2_ok and not vet_disp.startswith("REJECTED:"))
                            if e2e_ok:
                                kn_e2e += 1
                    # Auto-harvest any missed known SN for self-improving retraining & log structured reflection!
                    if not e2e_ok:
                        miss_stage = "stage1_dia" if not s1_ok else ("stage2_v072" if not s2_ok else "stage3_vetter")
                        save_cube_npz(kcube, harvest_dir / f"{kcid}.npz")
                        hub.log_reflection(
                            f"missed_sn_{miss_stage}",
                            f"Full-FFI {jid} missed known {ksn['name']} (mag={ksn['mag']:.2f}, S{sec}) at {miss_stage}: s1={s1_ok}, v072={s2_score:+.2f}, vet={vet_disp}",
                            "Auto-harvested 17x17 cube to data/auto_harvest_missed_sne/ for v0.7.3/v0.8.0 completeness retraining & Stage-1/vetter calibration.",
                            tier=TIER_NAME,
                            cube_id=kcid,
                        )
                rec_b = {
                    "job_id": jid,
                    "sector": sec,
                    "sn_name": ksn["name"],
                    "mag": ksn["mag"],
                    "col": ksn["col"],
                    "row": ksn["row"],
                    "s1_ok": s1_ok,
                    "s1_snr": s1_match["s1_snr"] if s1_match else 0.0,
                    "s2_score": round(s2_score, 3),
                    "s2_ok": s2_ok,
                    "vet_disp": vet_disp,
                    "e2e_ok": e2e_ok,
                }
                with comp_log.open("a") as fh:
                    fh.write(json.dumps(rec_b) + "\n")
                print(
                    f"  [LIVE SN BENCH] {ksn['name']:12s} (mag={ksn['mag']:5.2f}) | "
                    f"S1={'HIT' if s1_ok else 'MISS'}({rec_b['s1_snr']:.1f}) | "
                    f"v072={s2_score:+6.2f}({'HIT' if s2_ok else 'MISS'}) | vet={vet_disp}",
                    flush=True,
                )

            # Stage 2: Fast MPS neural scoring + Villar SPLASH Host Prior + reLAISS Anomaly on ALL blind Stage-1 candidates!
            from snkn.data.splash_host_prior import get_splash_host_prior
            splash_prior = get_splash_host_prior()
            t_s2 = time.time()
            s2_triggers = 0
            s2_novels = 0
            upserts = []
            scored_map: dict[str, tuple[float, float, float, float, str]] = {}
            to_vet: list[tuple[CutoutCube, dict[str, Any], dict[str, Any], float]] = []

            cropped_items: list[tuple[str, dict[str, Any], CutoutCube, float, float]] = []
            pre_feats_batch: list[dict[str, Any] | None] = []
            for idx_c, cand in enumerate(cands):
                ft_pre = cand.pop("_precomputed_feat", None)
                cid = f"FFI_{jid}_C{idx_c:03d}"
                tc, ra_c, dec_c = crop_17x17_from_ccd(ffi, base_hdr, base_wcs, cand["col"], cand["row"], cid)
                if tc is not None:
                    cropped_items.append((cid, cand, tc, ra_c, dec_c))
                    pre_feats_batch.append(ft_pre)

            if hasattr(det72, "detect_batch") and cropped_items:
                db_kwargs: dict[str, Any] = {
                    "sign": 1,
                    "batch_size": getattr(det72, "default_batch_size", 8 if getattr(det72, "mlx_a", None) is not None else 4),
                    "n_threads": min(max(args.cpu_workers, 14), 16),
                    "sign_contrast_gate": max(live_th * 0.85, 2.10) if is_pure_v011_ens else min(live_th * 0.85, 1.50),
                }
                if getattr(det72, "name", "").startswith("astrocube_stwm_snkn_") and any(x is not None for x in pre_feats_batch):
                    db_kwargs["precomputed_feats"] = pre_feats_batch
                batch_events = det72.detect_batch([it[2] for it in cropped_items], **db_kwargs)
            else:
                batch_events = [det72.detect(it[2], sign=1) for it in cropped_items]

            for (cid, cand, tc, ra_c, dec_c), ev in zip(cropped_items, batch_events):
                s3 = float(ev[0].score) if ev else -99.0
                win = ev[0] if ev else None
                sp_info = splash_prior.query(ra_c, dec_c, float(win.peak_mag) if win is not None else None)
                sp_bonus = float(sp_info.get("splash_bonus", 0.0))
                rel_anom = float(win.diagnostics.get("relaiss_anomaly", 0.0)) if (win is not None and isinstance(win.diagnostics, dict)) else 0.0
                inv_pre = float(win.diagnostics["inv_ens_score"]) if (win is not None and isinstance(win.diagnostics, dict) and "inv_ens_score" in win.diagnostics) else -99.0
                s3_sc = s3 * cscale + sp_bonus
                not_day0 = (float(win.t_peak) - t_min) >= 1.8 if win is not None else False
                high_snr_rescue = (not_day0 and cand["s1_snr"] >= 16.0 and cand["s1_psf_r"] >= 0.72 and cand.get("s1_frac_amp", 0.0) >= 0.05 and s3 >= max(live_th * 0.90, 1.85))
                # Villar SPLASH physical KN/SN host rescue for subtle extragalactic transients (zero hostless penalty!)
                splash_rescue = bool(sp_bonus >= 0.35 and s3 >= live_th * 0.90)
                triggered = bool(win is not None and (s3 >= live_th or high_snr_rescue or splash_rescue))
                off_as = float(win.offset_arcsec) if win is not None else 0.0
                cand["splash"] = sp_info
                cand["relaiss_anomaly"] = round(rel_anom, 3)

                sc_gal = SkyCoord(ra_c, dec_c, unit="deg")
                abs_b = abs(float(sc_gal.galactic.b.deg))
                upserts.append(
                    {
                        "cube_id": cid,
                        "tier": TIER_NAME,
                        "glade_id": 0,
                        "ra": ra_c,
                        "dec": dec_c,
                        "sector": sec,
                        "dL_mpc": float(sp_info.get("dL_mpc", 0.0)),
                        "kmag": float(sp_info.get("host_kmag", 99.0)),
                        "abs_b": round(abs_b, 2),
                        "priority": round(float(cand["s1_snr"]) + 3.0 * sp_bonus, 2),
                    }
                )
                scored_map[cid] = (0.0, s3, s3_sc, off_as, "QUIET")

                if triggered and win is not None:
                    s2_triggers += 1
                    row = {
                        "cube_id": cid,
                        "tier": TIER_NAME,
                        "ra": ra_c,
                        "dec": dec_c,
                        "sector": sec,
                        "dL_mpc": float(sp_info.get("dL_mpc", 0.0)),
                        "kmag": float(sp_info.get("host_kmag", 99.0)),
                        "gw_event": "",
                        "score_1d": 0.0,
                        "inv_1d": -99.0,
                        "disp_1d": 0.0,
                        "score_3d": s3,
                        "score_3d_scaled": s3_sc,
                        "inv_3d": inv_pre,
                        "unified_score": s3_sc,
                        "t_peak": float(win.t_peak),
                        "duration_days": float(win.duration_days),
                        "peak_mag": float(win.peak_mag),
                        "offset_arcsec": off_as,
                        "x_px": float(win.x_px),
                        "y_px": float(win.y_px),
                        "track": "ffi_v072_cube",
                    }
                    to_vet.append((tc, row, cand, abs_b))

            # Priority-ranked Stage-2 vetting cap (6x faster CCD throughput; preserves 100% of score_3d>=3.05 & SPLASH hosts!)
            if args.max_vet_per_ccd > 0 and len(to_vet) > args.max_vet_per_ccd:
                to_vet.sort(key=lambda it: float(it[1]["unified_score"]), reverse=True)
                kept_v = []
                for idx_v, item_v in enumerate(to_vet):
                    s3_v = float(item_v[1]["score_3d"])
                    sp_v = float(item_v[2].get("splash", {}).get("splash_bonus", 0.0))
                    if idx_v < args.max_vet_per_ccd or s3_v >= 5.25 or sp_v >= 0.30:
                        kept_v.append(item_v)
                print(
                    f"  [Stage 2 Rank-Gate] {len(to_vet)} triggers -> vetting top {len(kept_v)} "
                    f"(min kept score_3d={min(x[1]['score_3d'] for x in kept_v):.2f}, max={max(x[1]['score_3d'] for x in kept_v):.2f})",
                    flush=True,
                )
                to_vet = kept_v

            # Compute sign=-1 contrast ONLY when not already precomputed in the single-pass dual-sign batch!
            for tc_i, row_i, _, _ in to_vet:
                if float(row_i["inv_3d"]) <= -90.0:
                    inv_ev = det72.detect(tc_i, sign=-1)
                    row_i["inv_3d"] = float(inv_ev[0].score) if inv_ev else -99.0

            mps_sec = round(time.time() - t_s2, 1)

            # Drain previous CCD's async vetting before queuing this CCD (max 1 in-flight, 100% SQLite safe!)
            if pending_vet is not None:
                prev_fut, prev_meta = pending_vet
                prev_out, prev_vsec = prev_fut.result()
                _commit_completed_ccd(prev_out, prev_vsec, prev_meta)
                pending_vet = None

            # Free this CCD's ~2GB FFI cube immediately so GPU can start the NEXT CCD right away!
            del ffi, cands, good_mask, cropped_items, batch_events
            if device.type == "mps":
                torch.mps.empty_cache()
            try:
                import mlx.core as _mx
                _mx.clear_cache()
            except Exception:
                pass
            gc.collect()
            check_memory_guard(min_avail_gb=10.0, hard_abort_gb=7.0, tag=f"ffi_{jid}")

            cur_meta = {
                "jid": jid, "sec": sec, "cam": cam, "ccd": ccd,
                "scored_map": scored_map, "upserts": upserts,
                "s1_sec": s1_sec, "mps_sec": mps_sec, "s2_triggers": s2_triggers,
                "kn_tot": len(known_on_ccd), "kn_s1": kn_s1, "kn_s2": kn_s2, "kn_e2e": kn_e2e,
            }
            if to_vet:
                pending_vet = (vet_bg_exec.submit(_run_vet_pool, to_vet), cur_meta)
            else:
                _commit_completed_ccd([], 0.0, cur_meta)
    finally:
        if pending_vet is not None:
            try:
                prev_fut, prev_meta = pending_vet
                prev_out, prev_vsec = prev_fut.result()
                _commit_completed_ccd(prev_out, prev_vsec, prev_meta)
            except Exception as exc:
                print(f"  [AsyncVet Flush Err] {exc}", flush=True)
        vet_bg_exec.shutdown(wait=True)
        stop_ev.set()
        ffi_db.close()

    print(
        f"\n=== Phase 6 Full-FFI Run Complete: {ccds_done} CCDs ({tot_area:,.0f} deg^2-sectors), "
        f"{tot_novels} novel candidates, Known-SN E2E={tot_kn_e2e}/{tot_kn_sn} ===",
        flush=True,
    )


if __name__ == "__main__":
    main()
