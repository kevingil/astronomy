"""CutoutCube data structure, fast cadence binning, orbit splitting, and compressed NPZ I/O."""

from __future__ import annotations

import dataclasses
import json
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import numpy as np


@dataclass
class CutoutCube:
    """Standardized TESS FFI pixel cutout cube."""

    cube_id: str
    time: np.ndarray  # float64 (T,) BTJD
    flux: np.ndarray  # float32 (T, H, W) e-/s
    flux_err: np.ndarray  # float32 (T, H, W) e-/s
    quality: np.ndarray  # int32 (T,)
    target_xy: tuple[float, float]
    ra: float
    dec: float
    sector: int
    camera: int = 0
    ccd: int = 0
    cadence_sec: float = 1800.0
    zp_tess: float = 20.44
    meta: dict[str, Any] = field(default_factory=dict)


@dataclass
class CandidateEvent:
    """A candidate transient brightening detected in a CutoutCube."""

    cube_id: str
    score: float
    t_peak: float
    t_start: float
    duration_days: float
    peak_flux_eps: float
    peak_mag: float
    track: str
    x_px: float = 0.0
    y_px: float = 0.0
    offset_arcsec: float = 0.0
    loops_used: int = 4
    diagnostics: dict[str, Any] = field(default_factory=dict)


def bin_cube_to_cadence(
    cube: CutoutCube,
    target_dt_days: float = 1.0 / 48.0,  # 30 minutes
    min_bin_frames: int = 1,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Extract good frames and bin high-cadence (200s/600s) cubes to target_dt_days via prefix sums."""
    t = np.asarray(cube.time, dtype=np.float64)
    f = np.asarray(cube.flux, dtype=np.float32)
    fe = np.asarray(cube.flux_err, dtype=np.float32)
    q = np.asarray(cube.quality, dtype=np.int32)

    good = (q == 0) & np.isfinite(t) & np.all(np.isfinite(f), axis=(1, 2))
    if np.sum(good) < 20:
        H, W = f.shape[1], f.shape[2]
        return np.empty(0), np.empty((0, H, W), dtype=np.float32), np.empty((0, H, W), dtype=np.float32)

    t_g = t[good]
    f_g = f[good]
    fe_g = np.where(np.isfinite(fe[good]) & (fe[good] > 0), fe[good], 1.0)

    order = np.argsort(t_g)
    t_g, f_g, fe_g = t_g[order], f_g[order], fe_g[order]

    dts = np.diff(t_g)
    dts = dts[(dts > 0) & (dts < 0.2)]
    med_dt = float(np.median(dts)) if len(dts) else target_dt_days
    if med_dt >= 0.8 * target_dt_days:
        return t_g, f_g, fe_g

    bin_idx = np.floor((t_g - t_g[0]) / target_dt_days).astype(np.int64)
    _, starts, counts = np.unique(bin_idx, return_index=True, return_counts=True)
    keep = counts >= min_bin_frames
    starts, counts = starts[keep], counts[keep]

    M = len(starts)
    H, W = f_g.shape[1], f_g.shape[2]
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


def standardize_cube_30m(cube: CutoutCube) -> CutoutCube:
    """Standardize 200s/600s cubes to 30-min cadence while preserving photon SNR."""
    if cube.cadence_sec >= 1400.0:
        return cube
    tb, fb, feb = bin_cube_to_cadence(cube, target_dt_days=1.0 / 48.0)
    if len(tb) < 20:
        return cube
    return dataclasses.replace(
        cube,
        time=tb,
        flux=fb,
        flux_err=feb,
        quality=np.zeros(len(tb), dtype=np.int32),
        cadence_sec=1800.0,
    )


def split_orbits(t: np.ndarray, gap_days: float = 0.5) -> list[np.ndarray]:
    """Split time array indices into contiguous TESS orbits separated by downlink gaps."""
    if len(t) == 0:
        return []
    gaps = np.where(np.diff(t) > gap_days)[0] + 1
    return [p for p in np.split(np.arange(len(t)), gaps) if len(p) >= 10]


def save_cube_npz(cube: CutoutCube, path: Path) -> None:
    """Save a CutoutCube to compressed .npz."""
    path.parent.mkdir(parents=True, exist_ok=True)
    header_json = json.dumps(
        {
            "cube_id": cube.cube_id,
            "target_xy": list(cube.target_xy),
            "ra": cube.ra,
            "dec": cube.dec,
            "sector": cube.sector,
            "camera": cube.camera,
            "ccd": cube.ccd,
            "cadence_sec": cube.cadence_sec,
            "zp_tess": cube.zp_tess,
            "meta": cube.meta,
        }
    )
    np.savez_compressed(
        path,
        time=cube.time,
        flux=cube.flux.astype(np.float32),
        flux_err=cube.flux_err.astype(np.float32),
        quality=cube.quality.astype(np.int32),
        header_json=np.array(header_json),
    )


def load_cube_npz(path: Path) -> CutoutCube:
    """Load a CutoutCube from compressed .npz."""
    with np.load(path, allow_pickle=False) as d:
        hdr = json.loads(str(d["header_json"]))
        return CutoutCube(
            cube_id=hdr["cube_id"],
            time=d["time"],
            flux=d["flux"],
            flux_err=d["flux_err"],
            quality=d["quality"],
            target_xy=(float(hdr["target_xy"][0]), float(hdr["target_xy"][1])),
            ra=float(hdr["ra"]),
            dec=float(hdr["dec"]),
            sector=int(hdr["sector"]),
            camera=int(hdr["camera"]),
            ccd=int(hdr["ccd"]),
            cadence_sec=float(hdr["cadence_sec"]),
            zp_tess=float(hdr.get("zp_tess", 20.44)),
            meta=hdr.get("meta", {}),
        )
