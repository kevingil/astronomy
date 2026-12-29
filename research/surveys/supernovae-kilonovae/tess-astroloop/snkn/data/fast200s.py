"""AstroLoop v0.7.0: Native 200-Second Fast-Transient Zoom & M-Dwarf Flare Discriminator.

Cycles 5-8 TESS FFIs have native 200-second cadence (9x sharper than 30-min standardized cubes).
Extracting a peak-centered +-12 hour native-cadence zoom window enables:
  1. Ultra-clean rejection of fast stellar flares (FRED FWHM < 25 min, rapid exponential decay)
  2. High-SNR discovery of shock breakout flashes (0.5-6h) & orphan GRB optical afterglows (10m-6h)
  3. Native fast-branch input tensor (L_fast=256 x 5x5) for AstroLoop v0.7.0 Multi-Resolution architecture.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any

import numpy as np

from .cube import CutoutCube


@dataclass
class Fast200sZoom:
    """Peak-centered native-cadence (200s or 600s) zoom window & physical morphology metrics."""

    cadence_sec: float
    n_frames: int
    times_rel_hours: np.ndarray  # (N,) hours relative to peak
    flux_3x3_eps: np.ndarray  # (N,) sky-subtracted 3x3 aperture flux (e-/s)
    fwhm_minutes: float
    rise_minutes: float
    fade_minutes: float
    peak_snr_native: float
    is_fast_stellar_flare: bool  # True if classic fast M-dwarf flare (FWHM <= 45 min, fast rise < 15 min)
    is_shock_or_afterglow_timescale: bool  # True if 45 min < FWHM <= 12 hours


def extract_native_fast_zoom(
    raw_cube: CutoutCube,
    t_peak_btjd: float,
    x_px: float,
    y_px: float,
    half_window_hours: float = 12.0,
) -> Fast200sZoom | None:
    """Extract peak-centered native-cadence light curve & measure exact rise/fade/FWHM in minutes."""
    ok = (raw_cube.quality == 0) & np.isfinite(raw_cube.time)
    if np.sum(ok) < 30:
        return None
    t_all = raw_cube.time[ok].astype(np.float64)
    dt_med_sec = float(np.median(np.diff(t_all)) * 86400.0)
    if dt_med_sec > 900.0:  # Only meaningful for native 200s (Cycles 5-8) or 600s (Cycles 3-4) cadences!
        return None

    half_d = half_window_hours / 24.0
    m_win = np.abs(t_all - t_peak_btjd) <= half_d
    m_bg = (np.abs(t_all - t_peak_btjd) > half_d) & (np.abs(t_all - t_peak_btjd) <= 4.0)
    if np.sum(m_win) < 15 or np.sum(m_bg) < 20:
        return None

    fl_ok = raw_cube.flux[ok].astype(np.float64)
    T, H, W = fl_ok.shape
    ix = int(np.clip(round(x_px), 1, W - 2))
    iy = int(np.clip(round(y_px), 1, H - 2))

    border = np.ones((H, W), dtype=bool)
    border[2 : H - 2, 2 : W - 2] = False
    sky = np.nanmedian(fl_ok[:, border], axis=1)
    ap3 = np.sum(fl_ok[:, iy - 1 : iy + 2, ix - 1 : ix + 2], axis=(1, 2)) - 9.0 * sky

    bg_vals = ap3[m_bg]
    bg_med = float(np.nanmedian(bg_vals))
    dd = np.diff(bg_vals)
    sig_diff = float(np.nanmedian(np.abs(dd - np.nanmedian(dd))) * 1.4826 / np.sqrt(2.0)) + 1e-4

    t_w = t_all[m_win]
    f_w = ap3[m_win] - bg_med
    pk_i = int(np.nanargmax(f_w))
    pk_val = float(f_w[pk_i])
    pk_snr = pk_val / sig_diff
    t_pk_exact = float(t_w[pk_i])
    t_rel_h = (t_w - t_pk_exact) * 24.0

    # Measure exact half-max rise, fade, and FWHM in minutes
    half_lvl = 0.5 * pk_val
    above = f_w >= half_lvl
    # Contiguous run containing pk_i
    left = pk_i
    while left > 0 and above[left - 1]:
        left -= 1
    right = pk_i
    while right < len(f_w) - 1 and above[right + 1]:
        right += 1

    rise_min = max((t_pk_exact - float(t_w[left])) * 1440.0, dt_med_sec / 60.0)
    fade_min = max((float(t_w[right]) - t_pk_exact) * 1440.0, dt_med_sec / 60.0)
    fwhm_min = max((float(t_w[right]) - float(t_w[left])) * 1440.0, dt_med_sec / 60.0)

    is_flare = bool(pk_snr >= 5.0 and fwhm_min <= 45.0 and rise_min <= 20.0)
    is_sbo = bool(pk_snr >= 5.0 and 45.0 < fwhm_min <= 720.0)

    return Fast200sZoom(
        cadence_sec=round(dt_med_sec, 1),
        n_frames=int(len(t_w)),
        times_rel_hours=t_rel_h.astype(np.float32),
        flux_3x3_eps=f_w.astype(np.float32),
        fwhm_minutes=round(fwhm_min, 1),
        rise_minutes=round(rise_min, 1),
        fade_minutes=round(fade_min, 1),
        peak_snr_native=round(pk_snr, 2),
        is_fast_stellar_flare=is_flare,
        is_shock_or_afterglow_timescale=is_sbo,
    )


def summarize_fast_zoom(zoom: Fast200sZoom | None) -> dict[str, Any]:
    if zoom is None:
        return {"available": False}
    return {
        "available": True,
        "cadence_sec": zoom.cadence_sec,
        "fwhm_minutes": zoom.fwhm_minutes,
        "rise_minutes": zoom.rise_minutes,
        "fade_minutes": zoom.fade_minutes,
        "peak_snr_native": zoom.peak_snr_native,
        "is_fast_stellar_flare": zoom.is_fast_stellar_flare,
        "is_shock_or_afterglow_timescale": zoom.is_shock_or_afterglow_timescale,
    }


def extract_fast200s_tensor(
    raw_cube: CutoutCube,
    t_peak_btjd: float,
    x_px: float,
    y_px: float,
    n_bins: int = 256,
    half_window_hours: float = 12.0,
    sign: int = 1,
    clip_sigma: float = 40.0,
) -> dict[str, np.ndarray] | None:
    """Extract a sign-equivariant (n_bins, 32) native 200s/600s zoom tensor around t_peak ± half_window_hours.

    Channels (32):
      [0..24]  5x5 local pixel flux (sky-sub, quiet-baseline-sub, sigma_diff-normalized; flips with `sign`)
      [25]     Outer comparison-star mean diff flux (common-mode focus/glint monitor; unsigned)
      [26]     Sky background z-score (Earthshine monitor)
      [27]     |dSky/dt| normalized sky rate of change (Earthshine glint spike detector)
      [28]     Post-orbit-gap thermal-settling timer exp(-dt_after_gap / 0.5d) (attacks post-gap artifacts!)
      [29]     Log cadence scale log(dt_sec / 200.0)
      [30]     Valid bin mask (1.0 if populated else 0.0)
      [31]     Static local flux log1p(max(base_5x5_center, 0)) / 10.0 (bright foreground star context)
    """
    ok = (raw_cube.quality == 0) & np.isfinite(raw_cube.time)
    if np.sum(ok) < 30:
        return None
    t_all = raw_cube.time[ok].astype(np.float64)
    dt_arr = np.diff(t_all)
    dt_med_sec = float(np.median(dt_arr) * 86400.0)
    if dt_med_sec > 2000.0:
        return None

    # Compute time since nearest preceding >=0.18d orbit/downlink gap for every valid frame
    gap_idx = np.where(dt_arr >= 0.18)[0]
    gap_times = t_all[gap_idx + 1] if len(gap_idx) > 0 else np.array([], dtype=np.float64)
    post_gap_exp = np.zeros(len(t_all), dtype=np.float64)
    if len(gap_times) > 0:
        for gt in gap_times:
            dt_g = t_all - gt
            m_g = (dt_g >= 0.0) & (dt_g <= 2.5)
            post_gap_exp[m_g] = np.maximum(post_gap_exp[m_g], np.exp(-dt_g[m_g] / 0.50))

    half_d = half_window_hours / 24.0
    m_win = np.abs(t_all - t_peak_btjd) <= half_d
    m_bg = (np.abs(t_all - t_peak_btjd) > half_d) & (np.abs(t_all - t_peak_btjd) <= 4.0)
    if np.sum(m_win) < 12 or np.sum(m_bg) < 16:
        return None

    fl_ok = raw_cube.flux[ok].astype(np.float64)
    _, H, W = fl_ok.shape
    ix = int(np.clip(round(x_px), 2, W - 3))
    iy = int(np.clip(round(y_px), 2, H - 3))

    border = np.ones((H, W), dtype=bool)
    border[2 : H - 2, 2 : W - 2] = False
    sky = np.nanmedian(fl_ok[:, border], axis=1)
    sky_med = float(np.nanmedian(sky[m_bg]))
    sky_mad = float(1.4826 * np.nanmedian(np.abs(sky[m_bg] - sky_med))) + 1.0
    sky_z = np.clip((sky - sky_med) / sky_mad, -20.0, 20.0)
    dsky = np.abs(np.gradient(sky, np.maximum(t_all, 1e-6)))
    dsky_z = np.clip(dsky / (float(np.nanpercentile(dsky[m_bg], 90)) + 1.0), 0.0, 20.0)

    sub = fl_ok - sky[:, None, None]
    patch5 = sub[:, iy - 2 : iy + 3, ix - 2 : ix + 3].reshape(len(t_all), 25)
    bg_med5 = np.nanmedian(patch5[m_bg], axis=0)
    dd5 = np.diff(patch5[m_bg], axis=0)
    sig5 = 1.4826 * np.nanmedian(np.abs(dd5 - np.nanmedian(dd5, axis=0, keepdims=True)), axis=0) / np.sqrt(2.0)
    sig5 = np.maximum(sig5, 0.5)
    patch5_z = np.clip(float(sign) * (patch5 - bg_med5[None, :]) / sig5[None, :], -clip_sigma, clip_sigma)

    # Outer comparison-star reference (top 8 brightest border/outer pixels outside 5x5)
    outer_m = np.ones((H, W), dtype=bool)
    outer_m[iy - 2 : iy + 3, ix - 2 : ix + 3] = False
    base_full = np.nanmedian(sub[m_bg], axis=0)
    out_sc = np.where(outer_m, base_full, -np.inf).ravel()
    top8 = np.argsort(out_sc)[-8:]
    oy, ox = np.unravel_index(top8, (H, W))
    comp_ts = np.nanmean(sub[:, oy, ox], axis=1)
    c_med = float(np.nanmedian(comp_ts[m_bg]))
    c_dd = np.diff(comp_ts[m_bg])
    c_sig = float(1.4826 * np.nanmedian(np.abs(c_dd - np.nanmedian(c_dd))) / np.sqrt(2.0)) + 0.5
    comp_z = np.clip((comp_ts - c_med) / c_sig, -clip_sigma, clip_sigma)

    static_ctx = float(np.log1p(max(float(bg_med5[12]), 0.0)) / 10.0)
    cad_feat = float(np.log(max(dt_med_sec, 60.0) / 200.0))

    # Bin into fixed n_bins uniform time grid spanning [-half_window_hours, +half_window_hours]
    t_w = (t_all[m_win] - t_peak_btjd) * 24.0  # hours in [-H, +H]
    b_idx = np.clip(((t_w + half_window_hours) / (2.0 * half_window_hours) * n_bins).astype(np.int64), 0, n_bins - 1)
    counts = np.bincount(b_idx, minlength=n_bins)
    ok_b = counts > 0

    x = np.zeros((n_bins, 32), dtype=np.float32)
    t_grid = np.linspace(-half_window_hours, half_window_hours, n_bins, dtype=np.float32) / 24.0  # days
    mask = ok_b.astype(np.float32)

    p5_w = patch5_z[m_win]
    for c in range(25):
        s = np.bincount(b_idx, weights=np.nan_to_num(p5_w[:, c], nan=0.0), minlength=n_bins)
        x[ok_b, c] = (s[ok_b] / counts[ok_b]).astype(np.float32)

    for ch, arr in ((25, comp_z[m_win]), (26, sky_z[m_win]), (27, dsky_z[m_win]), (28, post_gap_exp[m_win])):
        s = np.bincount(b_idx, weights=np.nan_to_num(arr, nan=0.0), minlength=n_bins)
        x[ok_b, ch] = (s[ok_b] / counts[ok_b]).astype(np.float32)

    x[ok_b, 29] = cad_feat
    x[:, 30] = mask
    x[ok_b, 31] = static_ctx

    return {
        "x": x,
        "times": t_grid,
        "mask": mask,
        "cadence_sec": np.array(dt_med_sec, dtype=np.float32),
    }
