"""7-gate candidate vetting report and Before/During/After cutout figure generator."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

from .catalogs import run_known_object_checks
from .detectors.base import CandidateEvent, CutoutCube


def make_bda_figure(
    cube: CutoutCube,
    event: CandidateEvent,
    resid_cube: np.ndarray,
    t_g: np.ndarray,
    lc_flux: np.ndarray,
    lc_snr: np.ndarray,
    out_path: Path,
    title: str = "",
) -> Path:
    """Generate a publication-grade Before / During / After cutout + light-curve diagnostic figure."""
    out_path.parent.mkdir(parents=True, exist_ok=True)
    tp = event.t_peak
    dur = max(event.duration_days, 1.5)

    # Define Before, During, After time masks
    m_during = np.abs(t_g - tp) <= min(max(0.5 * dur, 0.75), 3.0)
    m_before = t_g < (tp - max(1.5, 0.8 * dur))
    m_after = t_g > (tp + max(2.0, 1.5 * dur))

    # Fallbacks if event is near start or end of sector
    if np.sum(m_before) < 5:
        m_before = np.arange(len(t_g)) < max(10, len(t_g) // 6)
    if np.sum(m_after) < 5:
        m_after = np.arange(len(t_g)) > len(t_g) - max(10, len(t_g) // 6)
    if np.sum(m_during) < 3:
        idx = int(np.argmin(np.abs(t_g - tp)))
        m_during = np.abs(np.arange(len(t_g)) - idx) <= 3

    img_before = np.nanmedian(resid_cube[m_before], axis=0)
    img_during = np.nanmedian(resid_cube[m_during], axis=0)
    img_after = np.nanmedian(resid_cube[m_after], axis=0)

    # Common symmetric color scale anchored to during image
    vmax = float(np.nanpercentile(np.abs(img_during), 99))
    vmax = max(vmax, 1.0)

    fig = plt.figure(figsize=(11, 6.2), dpi=130)
    gs = fig.add_gridspec(2, 3, height_ratios=[1.0, 1.05], hspace=0.35, wspace=0.25)

    tx, ty = cube.target_xy
    for col, (lbl, img, m) in enumerate(
        [
            (f"Before (N={int(np.sum(m_before))})", img_before, m_before),
            (f"During Peak (N={int(np.sum(m_during))})", img_during, m_during),
            (f"After (N={int(np.sum(m_after))})", img_after, m_after),
        ]
    ):
        ax = fig.add_subplot(gs[0, col])
        im = ax.imshow(img, origin="lower", cmap="RdBu_r", vmin=-vmax, vmax=vmax)
        ax.plot(tx, ty, "+", color="lime", ms=10, mew=1.5, label="Host")
        if col == 1 and (event.centroid_dx != 0 or event.centroid_dy != 0):
            ax.plot(tx + event.centroid_dx, ty + event.centroid_dy, "o", mfc="none", mec="gold", ms=8, mew=1.5)
        ax.set_title(lbl, fontsize=10)
        ax.set_xlabel("X (21\"/pix)")
        if col == 0:
            ax.set_ylabel("Y (21\"/pix)")
        plt.colorbar(im, ax=ax, fraction=0.046, pad=0.04)

    # Bottom panel: cleaned ePSF flux light curve + matched-filter score
    ax_lc = fig.add_subplot(gs[1, :])
    ax_lc.plot(t_g, lc_flux, ".", color="#4c78a8", alpha=0.45, ms=3, label="Cleaned ePSF flux (e-/s)")
    ax_lc.axhline(0.0, color="k", lw=0.7, ls="--", alpha=0.5)
    ax_lc.axvline(tp, color="#e45756", lw=1.2, ls="-", alpha=0.8, label=f"Peak BTJD {tp:.2f} (T~{event.peak_mag:.2f})")
    ax_lc.axvspan(t_g[m_during][0], t_g[m_during][-1], color="#e45756", alpha=0.12)
    ax_lc.set_xlabel("TESS BTJD (days)")
    ax_lc.set_ylabel("Difference Flux (e-/s)", color="#4c78a8")
    ax_lc.legend(loc="upper left", fontsize=8.5)

    ax_snr = ax_lc.twinx()
    ax_snr.plot(t_g, lc_snr, "-", color="#f58518", lw=1.3, alpha=0.9, label="Matched-Filter Score")
    ax_snr.set_ylabel("Calibrated Score", color="#f58518")

    hdr = title or (
        f"{cube.cube_id} | S{cube.sector} Cam{cube.camera} CCD{cube.ccd} | "
        f"score={event.score:.2f} | T_peak={event.peak_mag:.2f} | track={event.track} | "
        f"stat_LLR={event.stationary_llr:.1f}"
    )
    fig.suptitle(hdr, fontsize=10.5, fontweight="bold")
    fig.savefig(out_path, bbox_inches="tight")
    plt.close(fig)
    return out_path
