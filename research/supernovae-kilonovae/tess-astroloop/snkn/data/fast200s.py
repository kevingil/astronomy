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
