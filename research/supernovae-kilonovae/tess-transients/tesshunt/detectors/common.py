"""Shared fast signal-processing helpers for hillclimbing detectors."""

from __future__ import annotations

import numpy as np

from .base import CutoutCube


def bin_cube_to_cadence(
    cube: CutoutCube,
    target_dt_days: float = 1.0 / 48.0,  # 30 minutes
    min_bin_frames: int = 1,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Extract good frames and optionally bin high-cadence (200s/600s) cubes to target_dt_days.

    Preserves exact inverse-variance / mean flux rate (e-/s) and propagates flux_err.
    Returns (t_bin, flux_bin, err_bin) with shapes (M,), (M, H, W), (M, H, W).
    """
    t = np.asarray(cube.time, dtype=np.float64)
    f = np.asarray(cube.flux, dtype=np.float32)
    fe = np.asarray(cube.flux_err, dtype=np.float32)
    q = np.asarray(cube.quality, dtype=np.int32)

    good = (q == 0) & np.isfinite(t) & np.all(np.isfinite(f), axis=(1, 2))
    if np.sum(good) < 20:
        return np.empty(0), np.empty((0, f.shape[1], f.shape[2]), dtype=np.float32), np.empty((0, f.shape[1], f.shape[2]), dtype=np.float32)

    t_g = t[good]
    f_g = f[good]
    fe_g = np.where(np.isfinite(fe[good]) & (fe[good] > 0), fe[good], 1.0)

    # Sort chronologically just in case
    order = np.argsort(t_g)
    t_g = t_g[order]
    f_g = f_g[order]
    fe_g = fe_g[order]

    dts = np.diff(t_g)
    dts = dts[(dts > 0) & (dts < 0.2)]
    med_dt = float(np.median(dts)) if len(dts) else target_dt_days

    # If already >= 80% of target_dt_days (e.g. 30-min Prime Mission), return as-is!
    if med_dt >= 0.8 * target_dt_days:
        return t_g, f_g, fe_g

    # Fast vectorized bin averaging using fixed time grid anchored at t_g[0]
    bin_idx = np.floor((t_g - t_g[0]) / target_dt_days).astype(np.int64)
    uniq_bins, starts, counts = np.unique(bin_idx, return_index=True, return_counts=True)
    keep = counts >= min_bin_frames
    starts = starts[keep]
    counts = counts[keep]

    M = len(starts)
    H, W = f_g.shape[1], f_g.shape[2]
    t_out = np.empty(M, dtype=np.float64)
    f_out = np.empty((M, H, W), dtype=np.float32)
    fe_out = np.empty((M, H, W), dtype=np.float32)

    # Fast prefix-sum (cumsum) over flattened frames: O(T*H*W) with zero Python loops over frames
    f_flat = f_g.reshape(len(t_g), H * W).astype(np.float64)
    v_flat = (fe_g.reshape(len(t_g), H * W).astype(np.float64)) ** 2

    cs_t = np.concatenate([[0.0], np.cumsum(t_g)])
    cs_f = np.vstack([np.zeros((1, H * W)), np.cumsum(f_flat, axis=0)])
    cs_v = np.vstack([np.zeros((1, H * W)), np.cumsum(v_flat, axis=0)])

    ends = starts + counts
    c_f = counts[:, None].astype(np.float64)
    t_out = (cs_t[ends] - cs_t[starts]) / counts
    f_out = ((cs_f[ends] - cs_f[starts]) / c_f).reshape(M, H, W).astype(np.float32)
    fe_out = (np.sqrt(np.maximum(cs_v[ends] - cs_v[starts], 1e-12)) / c_f).reshape(M, H, W).astype(np.float32)
    return t_out, f_out, fe_out


def split_orbits(t: np.ndarray, gap_days: float = 0.5) -> list[np.ndarray]:
    """Split time array indices into contiguous TESS orbits separated by downlink gaps > gap_days."""
    if len(t) == 0:
        return []
    gaps = np.where(np.diff(t) > gap_days)[0] + 1
    parts = np.split(np.arange(len(t)), gaps)
    return [p for p in parts if len(p) >= 10]
