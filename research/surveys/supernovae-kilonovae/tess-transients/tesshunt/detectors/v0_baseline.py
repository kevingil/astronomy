"""Baseline v0 detector: standard single-sector median difference + 2D plane background + 3x3 aperture boxcar.

Reproduces the standard archival TESS transient baseline (~17.5-18.0 mag ceiling)
against which all hillclimbing methods are measured.
"""

from __future__ import annotations

import numpy as np
from scipy.ndimage import uniform_filter1d

from ..models import flux_eps_to_mag
from .base import CandidateEvent, CutoutCube


class BaselineV0Detector:
    name = "v0_baseline"
    version = "0.1"

    def __init__(self, boxcar_days: float = 1.0, ap_radius: int = 1):
        self.boxcar_days = boxcar_days
        self.ap_radius = ap_radius  # 1 => 3x3 pixel aperture

    def detect(self, cube: CutoutCube, sign: int = 1) -> list[CandidateEvent]:
        t = np.asarray(cube.time, dtype=np.float64)
        flux = np.asarray(cube.flux, dtype=np.float64)
        qual = np.asarray(cube.quality, dtype=np.int32)

        good = (qual == 0) & np.all(np.isfinite(flux), axis=(1, 2))
        if np.sum(good) < 30:
            return []

        t_g = t[good]
        f_g = flux[good]
        T, H, W = f_g.shape

        # 1. Per-frame scalar background subtraction using 20th percentile of outer border
        border = np.ones((H, W), dtype=bool)
        border[3 : H - 3, 3 : W - 3] = False
        bg_per_frame = np.nanpercentile(f_g[:, border], 25, axis=1)
        f_sub = f_g - bg_per_frame[:, None, None]

        # 2. Single-sector median reference subtraction
        ref = np.nanmedian(f_sub, axis=0)
        diff = f_sub - ref[None, :, :]

        # Apply sign (+1 for normal search, -1 for inverted-flux null control)
        diff = float(sign) * diff

        # 3. Simple 3x3 aperture sum around target_xy
        cx = int(np.clip(round(cube.target_xy[0]), 1, W - 2))
        cy = int(np.clip(round(cube.target_xy[1]), 1, H - 2))
        r = self.ap_radius
        lc = np.nansum(diff[:, cy - r : cy + r + 1, cx - r : cx + r + 1], axis=(1, 2))

        # 4. Robust MAD noise estimate on raw aperture LC
        med_lc = float(np.nanmedian(lc))
        mad = float(np.nanmedian(np.abs(lc - med_lc))) * 1.4826
        if not np.isfinite(mad) or mad <= 1e-6:
            return []

        # 5. Boxcar smoothing over boxcar_days
        dt_med = float(np.median(np.diff(t_g)))
        dt_med = max(dt_med, 1.0 / 720.0)
        win = max(3, int(round(self.boxcar_days / dt_med)))
        win = min(win, max(3, T // 4))
        lc_smooth = uniform_filter1d(lc - med_lc, size=win, mode="nearest")

        # Noise of boxcar assuming naive white noise sqrt(win) (intentionally naive baseline!)
        sigma_smooth = mad / np.sqrt(win)
        snr = lc_smooth / max(sigma_smooth, 1e-6)

        peak_idx = int(np.argmax(snr))
        peak_snr = float(snr[peak_idx])
        peak_flux = float(lc_smooth[peak_idx])
        if peak_flux <= 0:
            return []

        # Estimate FWHM duration around peak
        half = 0.5 * peak_flux
        above = lc_smooth >= half
        # Contiguous region containing peak_idx
        i0, i1 = peak_idx, peak_idx
        while i0 > 0 and above[i0 - 1]:
            i0 -= 1
        while i1 < T - 1 and above[i1 + 1]:
            i1 += 1
        dur = float(max(t_g[i1] - t_g[i0], dt_med))

        return [
            CandidateEvent(
                cube_id=cube.cube_id,
                score=peak_snr,
                t_peak=float(t_g[peak_idx]),
                t_start=float(t_g[i0]),
                duration_days=dur,
                peak_flux_eps=peak_flux,
                peak_mag=float(flux_eps_to_mag(peak_flux, zp=cube.zp_tess)),
                track="combined",
                diagnostics={"mad": mad, "win": win},
            )
        ]
