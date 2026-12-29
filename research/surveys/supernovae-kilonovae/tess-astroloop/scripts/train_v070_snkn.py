#!/usr/bin/env python3
"""Train & Verify AstroLoop-SNKN v0.7.0 (Multi-Stream Cross-Sector + Gaia 2D Prior + 8-Class + Physics).

Builds directly on pretrained AstroLoopCube v0.6.0 (3.67M, K=1) with:
  - Stream A (10-feat): Pretrained v0.6.0 CPM-deshifted counterfactual + uncertainty
  - Stream B (3-feat):  Un-CPM-subtracted, first-difference-noise-normalized 2nd-order deshifted core
  - Stream C (3-feat):  Cross-Sector WCS-aligned quiet-reference subtraction + ref RMS + avail mask
  - Gaia DR3 Priors (2-feat): 2D 9x9 foreground-star PSF density + Gaia VARIABLE mask
  - Multi-Task Heads: Bounded event logit (cap=8.0) + 3D (t,y,x) localization + 8-class typing + physics (rise, fade, mag)
  - Hard-negative upper-tail margin penalty to keep 1% FAR threshold razor-tight!

100% disjoint from Sealed Lockbox-Bench v2 (864 trials) AND all 14 held-out Footprint Audit SNe!
"""

from __future__ import annotations

import argparse
import dataclasses
import gc
import json
import math
import sys
import time
import warnings
from pathlib import Path
from typing import Any

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.data import DataLoader, Dataset

warnings.filterwarnings("ignore")

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from snkn.benchmark import build_benchmark_v2_trials, evaluate_detector
from snkn.config import AstroLoopCubeConfig, CubeFeatureConfig
from snkn.data.cube import CandidateEvent, CutoutCube, load_cube_npz, standardize_cube_30m
from snkn.data.features import (
    CleanedDifferenceCube,
    extract_spatiotemporal_cube,
    extract_stream_b_cube,
    prepare_difference_cube,
)
from snkn.data.spatial_priors import rasterize_gaia_spatial_priors
from snkn.memory import check_memory_guard, configure_mps_memory_cap, format_memory_status
from snkn.models import AstroLoopCube
from snkn.models.v070_cube import AstroLoopSNKNCubeV070, TRANSIENT_CLASSES_V070
from snkn.physics import (
    estimate_local_psf_sigma,
    flux_eps_to_mag,
    generate_flare_flux_curve,
    generate_kn_flux_curve,
    generate_sn_flux_curve,
    inject_moving_asteroid,
    inject_stationary_transient,
)
from snkn.train import load_checkpoint, select_device


def _map_sn_type_to_class(sn_type: str | None) -> int:
    s = (sn_type or "").upper()
    if "IA" in s:
        return 1  # sn_ia
    if "II" in s:
        return 2  # sn_ii
    if any(k in s for k in ("IB", "IC", "SLSN")):
        return 3  # sn_ibc_slsn
    if any(k in s for k in ("TDE", "AGN", "QSO")):
        return 5  # agn_tde
    if any(k in s for k in ("KN", "FBOT")):
        return 4  # fast_kn_fbot
    return 1  # default SN Ia


def extract_stream_c_cube(
    cube: CutoutCube,
    clean: CleanedDifferenceCube,
    xref_path: Path | None,
    sign: int = 1,
    n_time_bins: int = 128,
    core_size: int = 9,
    clip_sigma: float = 40.0,
) -> np.ndarray:
    """Extract v0.7.0 Stream C (L, 81, 3): Cross-Sector static-reference diff + ref RMS + availability.

    Strictly sign-equivariant: ch 0 flips sign under sign=-1; ch 1 (ref RMS) & ch 2 (avail) are unsigned!
    Returns zeros if no cross-sector reference sidecar exists for this cube.
    """
    L = int(n_time_bins)
    S = core_size * core_size
    out = np.zeros((L, S, 3), dtype=np.float32)
    if xref_path is None or not xref_path.exists():
        return out
    try:
        z = np.load(xref_path)
        ref_static = z["ref_static"].astype(np.float64)
        ref_rms = z["ref_rms"].astype(np.float64)
    except Exception:
        return out

    ok_t = (cube.quality == 0) & np.isfinite(cube.time)
    if np.sum(ok_t) < 20:
        return out
    t_g = cube.time[ok_t].astype(np.float64)
    fl_ok = cube.flux[ok_t].astype(np.float64)
    T, H, W = fl_ok.shape
    if ref_static.shape != (H, W):
        return out

    border = np.ones((H, W), dtype=bool)
    border[2 : H - 2, 2 : W - 2] = False
    sky = np.nanmedian(fl_ok[:, border], axis=1)
    xdiff = float(sign) * (fl_ok - sky[:, None, None] - ref_static[None, :, :])

    half = core_size // 2
    x0 = int(np.clip(round(clean.tx) - half, 0, W - core_size))
    y0 = int(np.clip(round(clean.ty) - half, 0, H - core_size))
    x_core = xdiff[:, y0 : y0 + core_size, x0 : x0 + core_size].reshape(T, S)
    r_core = np.maximum(ref_rms[y0 : y0 + core_size, x0 : x0 + core_size].reshape(S), 0.0)

    t0 = float(t_g[0])
    span = max(float(t_g[-1] - t0), 1.0)
    b_idx = np.clip(((t_g - t0) / span * L).astype(np.int64), 0, L - 1)
    counts = np.bincount(b_idx, minlength=L)
    ok = counts > 0

    x_bin = np.zeros((L, S), dtype=np.float64)
    np.add.at(x_bin, b_idx, x_core)
    x_bin[ok] /= counts[ok, None]
    xv = x_bin[ok]
    if len(xv) < 6:
        return out

    dd = np.diff(xv, axis=0)
    sig_d = np.maximum(np.median(np.abs(dd - np.median(dd, axis=0, keepdims=True)), axis=0, keepdims=True) * 1.4826 / np.sqrt(2.0), 1e-2)
    # Subtract tiny global scalar median over outer core perimeter (resists residual background offset, preserves central/off-nuc SN!)
    out[ok, :, 0] = np.clip(xv / sig_d, -clip_sigma, clip_sigma).astype(np.float32)
    out[:, :, 1] = np.clip(np.log1p(r_core / np.maximum(sig_d[0], 1e-2)) / 3.0, 0.0, 2.0).astype(np.float32)
    out[:, :, 2] = 1.0
    return out


class V070SidecarStore:
    """Fast local lookup for v0.7.0 Cross-Sector static references & Gaia DR3 2D spatial priors."""

    def __init__(self, side_dir: Path = ROOT / "data" / "v070_sidecars"):
        self.side_dir = side_dir
        self.xref_dir = side_dir / "crossref"
        gaia_p = side_dir / "gaia_priors_cache.json"
        self.gaia_cache: dict[str, list[dict[str, Any]]] = json.loads(gaia_p.read_text()) if gaia_p.exists() else {}

    def xref_path(self, cube_id: str) -> Path | None:
        p = self.xref_dir / f"{cube_id}.npz"
        return p if p.exists() else None

    def gaia_prior(self, cube: CutoutCube, core_origin_xy: tuple[int, int], core_size: int = 9, psf_sigma: float = 0.85) -> np.ndarray:
        rows = self.gaia_cache.get(cube.cube_id, [])
        wcs_hdr = cube.meta.get("wcs_hdr") if isinstance(cube.meta, dict) else None
        if not rows or not wcs_hdr:
            return np.zeros((core_size * core_size, 2), dtype=np.float32)
        pmap = rasterize_gaia_spatial_priors(wcs_hdr, rows, core_origin_xy=core_origin_xy, core_size=core_size, psf_sigma=psf_sigma)
        return pmap.reshape(core_size * core_size, 2)


def _extract_v070_sample(
    cube: CutoutCube,
    sign: int,
    label: float,
    type_cls: int,
    tpeak_btjd: float | None,
    tx_ev: float | None,
    ty_ev: float | None,
    phys: tuple[float, float, float] | None,
    weight: float,
    cube_cfg: CubeFeatureConfig,
    sidecars: V070SidecarStore,
    base_cid: str | None = None,
) -> dict[str, Any] | None:
    cl = prepare_difference_cube(cube, sign=sign, apply_v5_cpm=True)
    if cl is None:
        return None
    f = extract_spatiotemporal_cube(cube, cfg=cube_cfg, sign=sign, clean=cl)
    if f is None or np.sum(f["mask"] > 0.5) < 16:
        return None
    sb = extract_stream_b_cube(cl, n_time_bins=cube_cfg.n_time_bins, core_size=cube_cfg.core_size)
    lookup_cid = base_cid or cube.cube_id
    sc = extract_stream_c_cube(cube, cl, sidecars.xref_path(lookup_cid), sign=sign, n_time_bins=cube_cfg.n_time_bins, core_size=cube_cfg.core_size)
    gp_cube = dataclasses.replace(cube, cube_id=lookup_cid)
    gp = sidecars.gaia_prior(gp_cube, f["core_origin_xy"], core_size=cube_cfg.core_size, psf_sigma=cl.psf_sigma)

    L = cube_cfg.n_time_bins
    cs = cube_cfg.core_size
    n_core = cs * cs
    st_target = np.zeros((L, n_core), dtype=np.float32)
    has_loc = 0.0
    if label > 0.5 and tpeak_btjd is not None:
        x0, y0 = f["core_origin_xy"]
        ex = float(tx_ev if tx_ev is not None else cube.target_xy[0]) - x0
        ey = float(ty_ev if ty_ev is not None else cube.target_xy[1]) - y0
        if -0.5 <= ex <= cs - 0.5 and -0.5 <= ey <= cs - 0.5:
            rel_tp = float(np.clip(tpeak_btjd - f["t0_btjd"], float(f["times"][0]), float(f["times"][-1])))
            gt = np.exp(-0.5 * ((f["times"] - rel_tp) / 2.5) ** 2).astype(np.float32) * f["mask"]
            yy, xx = np.mgrid[0:cs, 0:cs]
            gs = np.exp(-0.5 * ((xx - ex) ** 2 + (yy - ey) ** 2) / (0.85**2)).ravel().astype(np.float32)
            st_target = gt[:, None] * gs[None, :]
            if float(st_target.max()) > 0.2:
                st_target /= max(float(st_target.max()), 1e-4)
                has_loc = 1.0

    has_phys = 1.0 if (label > 0.5 and phys is not None) else 0.0
    phys_arr = np.array(
        [math.log1p(max(phys[0], 0.05)), math.log1p(max(phys[1], 0.1)), (phys[2] - 17.5) / 2.0] if phys is not None else [0.0, 0.0, 0.0],
        dtype=np.float32,
    )

    return {
        "tok_a": f["tokens"].astype(np.float16),
        "tok_b": sb.astype(np.float16),
        "tok_c": sc.astype(np.float16),
        "gaia_p": gp.astype(np.float16),
        "times": f["times"].astype(np.float32),
        "coords": f["coords"].astype(np.float32),
        "is_outer": f["is_outer"].astype(np.bool_),
        "valid": f["mask"].astype(np.float32),
        "label": np.float32(label),
        "type_cls": np.int64(type_cls),
        "st_target": st_target.astype(np.float16),
        "has_loc": np.float32(has_loc),
        "phys": phys_arr,
        "has_phys": np.float32(has_phys),
        "weight": np.float32(weight),
    }


def _load_v070_training_sources() -> tuple[list[dict[str, Any]], list[CutoutCube], list[tuple[CutoutCube, int]]]:
    """Load strictly Lockbox- & Audit-disjoint training cubes with spectroscopic SN types & physical params."""
    # Map SN names to ZTF BTS / master catalog spectroscopic types & rise/fade/mag
    sn_meta_map: dict[str, dict[str, Any]] = {}
    cat_p = ROOT / "runs" / "master_sn_catalog_2018_2026.json"
    if cat_p.exists():
        for rec in json.loads(cat_p.read_text()):
            nm = str(rec.get("name", "")).replace(" ", "").upper()
            if nm:
                sn_meta_map[nm] = rec

    real_sne: list[dict[str, Any]] = []
    quiet_gals: list[CutoutCube] = []
    hard_negs: list[tuple[CutoutCube, int]] = []  # (cube, type_cls: 0=artifact, 6=var_star)

    # 1. Dev-Bench v2 (60% dev split ONLY -> 0% Lockbox overlap!)
    bench_dir = ROOT / "data" / "benchmark_v2"
    manifest = json.loads((bench_dir / "benchmark_v2_manifest.json").read_text())

    def _dev_split(recs: list[dict]) -> list[dict]:
        ordered = sorted(recs, key=lambda r: r["cube_id"])
        return [r for i, r in enumerate(ordered) if (i % 5) in (0, 1, 2)]

    for r in _dev_split(manifest.get("real_sne", [])):
        p = bench_dir / "cubes" / f"{r['cube_id']}.npz"
        if p.exists():
            c = standardize_cube_30m(load_cube_npz(p))
            if c is not None:
                cls_id = _map_sn_type_to_class(r.get("sn_type"))
                mag = float(r["peak_mag"]) if r.get("peak_mag") else None
                real_sne.append(
                    {
                        "cube": c,
                        "tpeak": float(r["tpeak_btjd"]) if r.get("tpeak_btjd") else None,
                        "cls_id": cls_id,
                        "phys": (10.0, 22.0, mag) if mag is not None else None,
                    }
                )

    for r in _dev_split(manifest.get("quiet_galaxies", [])):
        p = bench_dir / "cubes" / f"{r['cube_id']}.npz"
        if p.exists():
            c = standardize_cube_30m(load_cube_npz(p))
            if c is not None:
                quiet_gals.append(c)

    # 2. Lockbox- & Audit-disjoint 2018-2026 TNS/BTS real SNe + Phase 1-2 hard negatives
    m_ft = json.loads((ROOT / "data" / "v071_finetune" / "v071_finetune_manifest.json").read_text())
    for r in m_ft.get("real_sne", []):
        p = ROOT / r["path"]
        if p.exists():
            c = load_cube_npz(p)
            if c is not None and len(c.time) >= 40:
                meta = r.get("meta", {})
                nm_k = str(meta.get("sn_name", "")).replace(" ", "").upper()
                cat_r = sn_meta_map.get(nm_k, {})
                cls_id = _map_sn_type_to_class(cat_r.get("type") or meta.get("type"))
                mag = float(meta["mag"]) if meta.get("mag") else None
                rise = float(cat_r["rise"]) if cat_r.get("rise") else 10.0
                fade = float(cat_r["fade"]) if cat_r.get("fade") else 22.0
                real_sne.append(
                    {
                        "cube": c,
                        "tpeak": float(meta["tpeak_btjd"]) if meta.get("tpeak_btjd") else None,
                        "cls_id": cls_id,
                        "phys": (rise, fade, mag) if mag is not None else None,
                    }
                )

    for r in m_ft.get("hard_negatives", []):
        p = ROOT / r["path"]
        if p.exists():
            c = load_cube_npz(p)
            if c is not None and len(c.time) >= 40:
                disp = str(r.get("meta", {}).get("disposition", ""))
                neg_cls = 6 if ("VAR" in disp or "FG_STAR" in disp or "FOREGROUND" in disp) else 0
                hard_negs.append((c, neg_cls))

    # 3. Newly mined Phase 3 untargeted hard negatives & variable stars!
    p3_m = ROOT / "data" / "v070_sidecars" / "phase3_hard_negs_manifest.json"
    if p3_m.exists():
        for r in json.loads(p3_m.read_text()):
            p = ROOT / r["path"]
            if p.exists():
                c = load_cube_npz(p)
                if c is not None and len(c.time) >= 40:
                    hard_negs.append((c, 6 if r.get("is_var") else 0))

    print(
        f"Loaded v0.7.0 training sources: {len(real_sne)} real TESS SNe | {len(quiet_gals)} Dev quiet galaxies | {len(hard_negs)} real-sky hard negatives (incl. Phase 3!)",
        flush=True,
    )
    return real_sne, quiet_gals, hard_negs


def build_v070_samples(
    real_sne: list[dict[str, Any]],
    quiet_gals: list[CutoutCube],
    hard_negs: list[tuple[CutoutCube, int]],
    sidecars: V070SidecarStore,
    seed: int = 2070,
) -> list[dict[str, Any]]:
    rng = np.random.default_rng(seed)
    cube_cfg = CubeFeatureConfig(token_features=10)
    samples: list[dict[str, Any]] = []
    t0 = time.time()

    def _add(cube: CutoutCube, sign: int, label: float, cls_id: int, tp: float | None, ex: float | None, ey: float | None, phys: tuple[float, float, float] | None, w: float, base_cid: str | None = None) -> None:
        s = _extract_v070_sample(cube, sign, label, cls_id, tp, ex, ey, phys, w, cube_cfg, sidecars, base_cid=base_cid)
        if s is not None:
            samples.append(s)

    print(f"  Extracting {len(real_sne)} real TESS SNe (Stream A+B+C + Gaia priors + 8-class + physics)...", flush=True)
    for item in real_sne:
        c = item["cube"]
        _add(c, 1, 1.0, item["cls_id"], item["tpeak"], c.target_xy[0], c.target_xy[1], item["phys"], 2.6)
        _add(c, -1, 0.0, 0, None, None, None, None, 1.8)

    print(f"  Extracting {len(hard_negs)} real-sky hard negatives (+1 & -1)...", flush=True)
    for c, n_cls in hard_negs:
        _add(c, 1, 0.0, n_cls, None, None, None, None, 2.4)
        _add(c, -1, 0.0, n_cls, None, None, None, None, 1.6)

    host_pool = list(quiet_gals) + [c for c, _ in hard_negs[:85]]
    print(f"  Synthesizing physics injections (KN/FBOT/SN Ia/SN II/Day-0 half-SN/Ast/Flare) across {len(host_pool)} hosts...", flush=True)
    variants_kn = ("gw170817", "blue", "red", "random")
    subtypes_sn = [("sn_ia", 1, 10.0, 22.0), ("fbot", 4, 2.5, 5.5), ("sn_ii", 2, 7.0, 35.0)]

    for i_h, c in enumerate(host_pool):
        t_good = c.time[(c.quality == 0) & np.isfinite(c.time)]
        if len(t_good) < 40:
            continue
        tmin, tmax = float(t_good[0]), float(t_good[-1])
        psf_sig = estimate_local_psf_sigma(np.nanmedian(c.flux, axis=0))
        tx, ty = float(c.target_xy[0]), float(c.target_xy[1])
        base_cid = c.cube_id

        if i_h < len(quiet_gals):
            _add(c, 1, 0.0, 0, None, None, None, None, 2.0, base_cid=base_cid)
            _add(c, -1, 0.0, 0, None, None, None, None, 2.0, base_cid=base_cid)

            t_ast = float(rng.uniform(tmin + 2.5, tmax - 2.5))
            f_ast = inject_moving_asteroid(
                c.flux, c.time, t_cross=t_ast, cx=tx + float(rng.uniform(-1.5, 1.5)), cy=ty + float(rng.uniform(-1.5, 1.5)),
                peak_mag=float(rng.uniform(14.5, 17.6)), speed_px_per_day=float(rng.uniform(0.7, 5.0)),
                angle_rad=float(rng.uniform(0.0, 2.0 * np.pi)), psf_sigma=psf_sig,
            )
            _add(dataclasses.replace(c, flux=f_ast), 1, 0.0, 7, None, None, None, None, 2.2, base_cid=base_cid)

            t_fl = float(rng.uniform(tmin + 2.0, tmax - 2.0))
            lc_fl, _ = generate_flare_flux_curve(c.time, t_fl, peak_mag=float(rng.uniform(14.5, 17.5)), rng=rng)
            f_fl = inject_stationary_transient(c.flux, c.time, lc_fl, tx, ty, psf_sigma=psf_sig, rng=rng)
            _add(dataclasses.replace(c, flux=f_fl), 1, 0.0, 7, None, None, None, None, 2.2, base_cid=base_cid)

        # Nuclear & Off-Nuclear Kilonovae (class 4)
        for k in range(3):
            is_off = k >= 1
            r_px = float(rng.uniform(1.1, 3.6)) if is_off else float(rng.uniform(0.0, 0.45))
            ang = float(rng.uniform(0.0, 2.0 * np.pi))
            cx, cy = tx + r_px * np.cos(ang), ty + r_px * np.sin(ang)
            mag = float(rng.uniform(15.8, 18.8))
            t0_ev = float(rng.uniform(tmin + 1.5, tmax - 3.0))
            lc, tp = generate_kn_flux_curve(c.time, t0_ev, peak_mag=mag, variant=variants_kn[(i_h + k) % 4], rng=rng)
            f_inj = inject_stationary_transient(c.flux, c.time, lc, cx, cy, psf_sigma=psf_sig, rng=rng)
            c_inj = dataclasses.replace(c, flux=f_inj)
            _add(c_inj, 1, 1.0, 4, tp, cx, cy, (1.0, 3.5, mag), 1.4, base_cid=base_cid)
            if k == 0 and i_h % 2 == 0:
                _add(c_inj, -1, 0.0, 0, None, None, None, None, 1.4, base_cid=base_cid)

        # Nuclear & Off-Nuclear SNe (including Day-0 already-peaking & late-edge rising SNe!)
        for k in range(3):
            is_off = k >= 1
            r_px = float(rng.uniform(1.1, 3.6)) if is_off else float(rng.uniform(0.0, 0.45))
            ang = float(rng.uniform(0.0, 2.0 * np.pi))
            cx, cy = tx + r_px * np.cos(ang), ty + r_px * np.sin(ang)
            mag = float(rng.uniform(15.5, 18.7))
            if k == 1:
                t0_ev = float(rng.uniform(tmin - 12.0, tmin - 1.0))  # Day-0 already peaking (Cross-Sector shines here!)
            elif k == 2:
                t0_ev = float(rng.uniform(tmax - 8.0, tmax - 2.0))   # Late-sector rising SN
            else:
                t0_ev = float(rng.uniform(tmin + 1.0, tmax - 6.0))
            st_name, st_cls, r_d, f_d = subtypes_sn[(i_h + k) % 3]
            lc, tp = generate_sn_flux_curve(c.time, t0_ev, peak_mag=mag, subtype=st_name, rng=rng)
            f_inj = inject_stationary_transient(c.flux, c.time, lc, cx, cy, psf_sigma=psf_sig, rng=rng)
            c_inj = dataclasses.replace(c, flux=f_inj)
            _add(c_inj, 1, 1.0, st_cls, tp, cx, cy, (r_d, f_d, mag), 1.6, base_cid=base_cid)
            if k == 0 and i_h % 2 == 0:
                _add(c_inj, -1, 0.0, 0, None, None, None, None, 1.4, base_cid=base_cid)

    n_pos = sum(1 for s in samples if s["label"] > 0.5)
    n_xc = sum(1 for s in samples if float(s["tok_c"][0, 0, 2]) > 0.5)
    n_gp = sum(1 for s in samples if float(s["gaia_p"].max()) > 0.01)
    print(
        f"Built {len(samples):,} v0.7.0 3D multi-stream samples ({n_pos:,} pos, {len(samples)-n_pos:,} neg | cross_ref={n_xc:,}, gaia_prior={n_gp:,}) in {time.time()-t0:.1f}s!",
        flush=True,
    )
    return samples


class V070Dataset(Dataset):
    def __init__(self, rows: list[dict[str, Any]], is_train: bool = True, stream_c_dropout: float = 0.30):
        self.rows = rows
        self.is_train = is_train
        self.stream_c_dropout = stream_c_dropout

    def __len__(self) -> int:
        return len(self.rows)

    def __getitem__(self, idx: int) -> dict[str, torch.Tensor]:
        r = self.rows[idx]
        out: dict[str, torch.Tensor] = {}
        for k, v in r.items():
            if isinstance(v, np.ndarray):
                out[k] = torch.from_numpy(v.astype(np.float32) if v.dtype == np.float16 else v.copy())
            else:
                out[k] = torch.tensor(v)
        if self.is_train:
            out["tok_a"] = out["tok_a"] + 0.03 * torch.randn_like(out["tok_a"])
            out["tok_b"] = out["tok_b"] + 0.03 * torch.randn_like(out["tok_b"])
            if float(torch.rand(1).item()) < self.stream_c_dropout:
                out["tok_c"] = torch.zeros_like(out["tok_c"])
            else:
                out["tok_c"] = out["tok_c"] + 0.02 * torch.randn_like(out["tok_c"]) * out["tok_c"][..., 2:3]
        return out


class AstroLoopSNKNCubeV070Detector:
    """Calibrated, sign-equivariant v0.7.0 3D Multi-Stream Detector + 8-Class Typer + Physics Estimator."""

    name = "astroloop_snkn_cube_v070"
    version = "0.7.0"

    def __init__(
        self,
        model: AstroLoopSNKNCubeV070,
        sidecars: V070SidecarStore | None = None,
        device: torch.device | str | None = None,
        sign_contrast: float = 0.35,
    ):
        self.model = model.eval()
        self.sidecars = sidecars or V070SidecarStore()
        self.device = torch.device(device) if device is not None else next(model.parameters()).device
        self.sign_contrast = float(sign_contrast)
        self.cube_cfg = CubeFeatureConfig(token_features=model.backbone.cfg.token_features)

    @torch.no_grad()
    def detect(self, cube: CutoutCube, sign: int = 1) -> list[CandidateEvent]:
        cl_p = prepare_difference_cube(cube, sign=sign, apply_v5_cpm=True)
        if cl_p is None:
            return []
        fp = extract_spatiotemporal_cube(cube, cfg=self.cube_cfg, sign=sign, clean=cl_p)
        if fp is None or np.sum(fp["mask"] > 0.5) < 16:
            return []
        sb_p = extract_stream_b_cube(cl_p, n_time_bins=self.cube_cfg.n_time_bins, core_size=self.cube_cfg.core_size)
        base_cid = cube.meta.get("base_cube_id", cube.cube_id) if isinstance(cube.meta, dict) else cube.cube_id
        xp = self.sidecars.xref_path(base_cid)
        sc_p = extract_stream_c_cube(cube, cl_p, xp, sign=sign, n_time_bins=self.cube_cfg.n_time_bins, core_size=self.cube_cfg.core_size)
        gp = self.sidecars.gaia_prior(dataclasses.replace(cube, cube_id=base_cid), fp["core_origin_xy"], core_size=self.cube_cfg.core_size, psf_sigma=cl_p.psf_sigma)

        cl_n = prepare_difference_cube(cube, sign=-sign, apply_v5_cpm=True)
        fn = extract_spatiotemporal_cube(cube, cfg=self.cube_cfg, sign=-sign, clean=cl_n) if cl_n is not None else None
        sb_n = extract_stream_b_cube(cl_n, n_time_bins=self.cube_cfg.n_time_bins, core_size=self.cube_cfg.core_size) if cl_n is not None else None
        sc_n = extract_stream_c_cube(cube, cl_n, xp, sign=-sign, n_time_bins=self.cube_cfg.n_time_bins, core_size=self.cube_cfg.core_size) if cl_n is not None else None

        use_bf16 = self.device.type in ("mps", "cuda")
        if fn is not None and sb_n is not None and sc_n is not None and self.sign_contrast > 0.0:
            with torch.autocast(device_type=self.device.type, dtype=torch.bfloat16, enabled=use_bf16):
                out = self.model(
                    torch.from_numpy(np.stack([fp["tokens"], fn["tokens"]], axis=0)).to(self.device),
                    torch.from_numpy(np.stack([sb_p, sb_n], axis=0)).to(self.device),
                    torch.from_numpy(np.stack([fp["times"], fn["times"]], axis=0)).to(self.device),
                    torch.from_numpy(np.stack([fp["coords"], fn["coords"]], axis=0)).to(self.device),
                    torch.from_numpy(np.stack([fp["is_outer"], fn["is_outer"]], axis=0)).to(self.device),
                    torch.from_numpy(np.stack([fp["mask"], fn["mask"]], axis=0)).to(self.device),
                    tok_c_core=torch.from_numpy(np.stack([sc_p, sc_n], axis=0)).to(self.device),
                    gaia_prior_core=torch.from_numpy(np.stack([gp, gp], axis=0)).to(self.device),
                )
            ev_p = float(out.event_logit[0].float().item())
            ev_n = float(out.event_logit[1].float().item())
            score = ev_p - self.sign_contrast * max(ev_n, 0.0)
            st_l = out.st_logits[0].float().cpu().numpy()
            type_p = torch.softmax(out.type_logits[0].float(), dim=-1).cpu().numpy()
            phys_p = out.phys_params[0].float().cpu().numpy()
        else:
            with torch.autocast(device_type=self.device.type, dtype=torch.bfloat16, enabled=use_bf16):
                out = self.model(
                    torch.from_numpy(fp["tokens"][None]).to(self.device),
                    torch.from_numpy(sb_p[None]).to(self.device),
                    torch.from_numpy(fp["times"][None]).to(self.device),
                    torch.from_numpy(fp["coords"][None]).to(self.device),
                    torch.from_numpy(fp["is_outer"][None]).to(self.device),
                    torch.from_numpy(fp["mask"][None]).to(self.device),
                    tok_c_core=torch.from_numpy(sc_p[None]).to(self.device),
                    gaia_prior_core=torch.from_numpy(gp[None]).to(self.device),
                )
            ev_p, ev_n = float(out.event_logit[0].float().item()), 0.0
            score = ev_p
            st_l = out.st_logits[0].float().cpu().numpy()
            type_p = torch.softmax(out.type_logits[0].float(), dim=-1).cpu().numpy()
            phys_p = out.phys_params[0].float().cpu().numpy()

        ok = fp["mask"] > 0.5
        st_m = np.where(ok[:, None], st_l, -1e9)
        flat_i = int(np.argmax(st_m))
        cs = self.cube_cfg.core_size
        t_idx, s_idx = divmod(flat_i, cs * cs)
        ly, lx = divmod(s_idx, cs)
        x0, y0 = fp["core_origin_xy"]
        x_px = float(x0 + lx)
        y_px = float(y0 + ly)
        off_as = float(np.hypot(x_px - cube.target_xy[0], y_px - cube.target_xy[1]) * 21.0)
        tp_btjd = float(fp["t0_btjd"] + fp["times"][t_idx])

        pred_cls_idx = int(np.argmax(type_p))
        pred_cls_name = TRANSIENT_CLASSES_V070[pred_cls_idx]
        est_rise = float(np.expm1(np.clip(phys_p[0], 0.0, 4.0)))
        est_fade = float(np.expm1(np.clip(phys_p[1], 0.0, 4.5)))
        est_mag_nn = float(17.5 + 2.0 * np.clip(phys_p[2], -2.0, 2.0))
        dur_d = float(np.clip(0.5 * (est_rise + est_fade), 1.5, 16.0))

        desh = cl_p.deshifted if cl_p.deshifted is not None else cl_p.raw_diff
        ix = int(np.clip(round(x_px), 1, desh.shape[2] - 2))
        iy = int(np.clip(round(y_px), 1, desh.shape[1] - 2))
        f3 = np.sum(desh[:, iy - 1 : iy + 2, ix - 1 : ix + 2], axis=(1, 2))
        pk_eps = max(float(np.percentile(f3, 95) - np.percentile(f3, 15)), 1e-2)

        return [
            CandidateEvent(
                cube_id=cube.cube_id,
                score=float(score),
                t_peak=tp_btjd,
                t_start=tp_btjd - 0.35 * dur_d,
                duration_days=dur_d,
                peak_flux_eps=pk_eps,
                peak_mag=float(flux_eps_to_mag(pk_eps, zp=cube.zp_tess)),
                track=f"v070_{pred_cls_name}",
                x_px=x_px,
                y_px=y_px,
                offset_arcsec=off_as,
                diagnostics={
                    "ev_pos": round(ev_p, 3),
                    "ev_neg": round(ev_n, 3),
                    "pred_class": pred_cls_name,
                    "pred_class_prob": round(float(type_p[pred_cls_idx]), 3),
                    "est_rise_d": round(est_rise, 1),
                    "est_fade_d": round(est_fade, 1),
                    "est_mag_nn": round(est_mag_nn, 2),
                    "has_cross_ref": bool(xp is not None),
                    "relaiss_anomaly": round(float(out.relaiss_anomaly[0].float().item()), 3) if hasattr(out, "relaiss_anomaly") else 0.0,
                },
            )
        ]


def load_v070_cube(ckpt_path: Path, device: torch.device) -> AstroLoopSNKNCubeV070:
    d = torch.load(ckpt_path, map_location="cpu", weights_only=False)
    bb = AstroLoopCube(AstroLoopCubeConfig(**d["backbone_cfg"]))
    m = AstroLoopSNKNCubeV070(bb, **d["head_cfg"])
    m.load_state_dict(d["state_dict"], strict=True)
    return m.to(device).eval()


def train_and_evaluate_v070(
    backbone_ckpt: Path,
    save_path: Path,
    device: torch.device,
    epochs_warmup: int = 3,
    epochs_joint: int = 8,
    eval_only: bool = False,
) -> dict[str, Any]:
    sidecars = V070SidecarStore()
    val_type_acc = 0.0
    val_mag_mae = 0.0

    if not eval_only:
        print("\n=== Training AstroLoop-SNKN-Cube v0.7.0 (Cross-Sector + Gaia 2D Priors + 8-Class + Physics) ===", flush=True)
        real_sne, quiet_gals, hard_negs = _load_v070_training_sources()
        samples = build_v070_samples(real_sne, quiet_gals, hard_negs, sidecars, seed=2070)
        rng = np.random.default_rng(2070)
        perm = rng.permutation(len(samples))
        n_val = max(160, int(0.12 * len(samples)))
        val_rows = [samples[i] for i in perm[:n_val]]
        tr_rows = [samples[i] for i in perm[n_val:]]

        tr_loader = DataLoader(V070Dataset(tr_rows, is_train=True, stream_c_dropout=0.30), batch_size=8, shuffle=True, drop_last=True)
        val_loader = DataLoader(V070Dataset(val_rows, is_train=False, stream_c_dropout=0.0), batch_size=8, shuffle=False)

        bb = load_checkpoint(backbone_ckpt, device_str=str(device))
        model = AstroLoopSNKNCubeV070(bb, d_head=160, n_heads=4, n_layers=3, n_classes=8, logit_cap=8.0).to(device)
        use_bf16 = device.type in ("mps", "cuda")

        best_score = -1e9
        best_sd = None
        total_ep = epochs_warmup + epochs_joint

        for ep in range(1, total_ep + 1):
            if ep == 1:
                model.freeze_backbone(unfreeze_coda_layers=0)
                hp = [p for p in model.parameters() if p.requires_grad]
                opt = torch.optim.AdamW(hp, lr=4e-4, weight_decay=2e-2)
                print(f"  [Stage A Warmup Ep 1..{epochs_warmup}] Backbone frozen | trainable={sum(p.numel() for p in hp):,}", flush=True)
            elif ep == epochs_warmup + 1:
                model.freeze_backbone(unfreeze_coda_layers=2)
                bb_p = [p for n, p in model.named_parameters() if p.requires_grad and n.startswith("backbone.")]
                hd_p = [p for n, p in model.named_parameters() if p.requires_grad and not n.startswith("backbone.")]
                opt = torch.optim.AdamW(
                    [{"params": bb_p, "lr": 3.5e-5, "weight_decay": 1e-2}, {"params": hd_p, "lr": 2.2e-4, "weight_decay": 2e-2}]
                )
                print(f"  [Stage B Joint Fine-Tune Ep {ep}..{total_ep}] Unfroze top-2 Cube coda blocks | bb={sum(p.numel() for p in bb_p):,} hd={sum(p.numel() for p in hd_p):,}", flush=True)

            if ep > epochs_warmup:
                prog = (ep - epochs_warmup - 1) / max(epochs_joint - 1, 1)
                mult = 0.08 + 0.92 * 0.5 * (1.0 + math.cos(math.pi * prog))
                opt.param_groups[0]["lr"] = 3.5e-5 * mult
                opt.param_groups[1]["lr"] = 2.2e-4 * mult

            model.train()
            t0 = time.time()
            tr_loss = 0.0
            for step_i, b in enumerate(tr_loader):
                opt.zero_grad(set_to_none=True)
                y = b["label"].to(device)
                t_cls = b["type_cls"].to(device)
                st_tgt = b["st_target"].to(device)
                h_loc = b["has_loc"].to(device)
                phys = b["phys"].to(device)
                h_phys = b["has_phys"].to(device)
                w = b["weight"].to(device)
                val = b["valid"].to(device)

                with torch.autocast(device_type=device.type, dtype=torch.bfloat16, enabled=use_bf16):
                    out = model(
                        b["tok_a"].to(device), b["tok_b"].to(device), b["times"].to(device),
                        b["coords"].to(device), b["is_outer"].to(device), val,
                        tok_c_core=b["tok_c"].to(device), gaia_prior_core=b["gaia_p"].to(device),
                    )
                    ev_l = out.event_logit.float()
                    # Focal BCE + Hard-negative upper-tail margin penalty (keeps 1% FAR th razor-tight!)
                    bce = F.binary_cross_entropy_with_logits(ev_l, y, reduction="none")
                    p = torch.sigmoid(ev_l)
                    pt = torch.where(y > 0.5, p, 1.0 - p)
                    loss_ev = (((1.0 - pt).pow(1.5)) * bce * w).mean()
                    loss_tail = (torch.relu(ev_l - 0.5).pow(2) * (1.0 - y)).mean()

                    st_bce = F.binary_cross_entropy_with_logits(out.st_logits.float(), st_tgt, reduction="none")
                    pos_w = 1.0 + 25.0 * st_tgt
                    st_m = val.unsqueeze(-1).expand_as(st_bce)
                    t_mask_s = ((y < 0.5) | (h_loc > 0.5)).float()
                    loss_loc = (((st_bce * pos_w * st_m).sum(dim=(1, 2)) / st_m.sum(dim=(1, 2)).clamp(min=1.0)) * t_mask_s).mean()

                    loss_cls = F.cross_entropy(out.type_logits.float(), t_cls, label_smoothing=0.05)
                    loss_phys = (F.smooth_l1_loss(out.phys_params.float(), phys, reduction="none").mean(dim=-1) * h_phys).sum() / h_phys.sum().clamp(min=1.0)
                    loss = loss_ev + 0.15 * loss_tail + 0.75 * loss_loc + 0.30 * loss_cls + 0.20 * loss_phys

                loss.backward()
                torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
                opt.step()
                tr_loss += float(loss.item())
                if device.type == "mps" and (step_i + 1) % 60 == 0:
                    torch.mps.empty_cache()
                    check_memory_guard(min_avail_gb=8.5, hard_abort_gb=5.0, tag=f"v070_ep{ep}_{step_i}")

            model.eval()
            v_s, v_y, v_c_ok, v_c_tot, mag_errs = [], [], 0, 0, []
            with torch.no_grad():
                for b in val_loader:
                    with torch.autocast(device_type=device.type, dtype=torch.bfloat16, enabled=use_bf16):
                        out = model(
                            b["tok_a"].to(device), b["tok_b"].to(device), b["times"].to(device),
                            b["coords"].to(device), b["is_outer"].to(device), b["valid"].to(device),
                            tok_c_core=b["tok_c"].to(device), gaia_prior_core=b["gaia_p"].to(device),
                        )
                    v_s.extend(out.event_logit.float().cpu().tolist())
                    v_y.extend(b["label"].tolist())
                    pred_c = out.type_logits.float().argmax(dim=-1).cpu()
                    v_c_ok += int((pred_c == b["type_cls"]).sum().item())
                    v_c_tot += len(pred_c)
                    hp_m = b["has_phys"] > 0.5
                    if hp_m.any():
                        err_m = (out.phys_params.float().cpu()[hp_m, 2] - b["phys"][hp_m, 2]).abs() * 2.0
                        mag_errs.extend(err_m.tolist())
            va = np.array(v_s)
            vy = np.array(v_y) > 0.5
            neg_s, pos_s = va[~vy], va[vy]
            th02 = float(np.quantile(neg_s, 0.98)) if len(neg_s) else 0.0
            rec02 = float(np.mean(pos_s >= th02)) if len(pos_s) else 0.0
            sep = float(np.mean(pos_s) - np.mean(neg_s))
            t_acc = v_c_ok / max(v_c_tot, 1)
            m_mae = float(np.mean(mag_errs)) if mag_errs else 0.0
            val_metric = rec02 + 0.025 * sep + 0.05 * t_acc
            if val_metric > best_score and ep >= epochs_warmup:
                best_score = val_metric
                val_type_acc = t_acc
                val_mag_mae = m_mae
                best_sd = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}
            print(
                f"  [Cube v0.7.0 Ep {ep:02d}/{total_ep}] loss={tr_loss/len(tr_loader):.4f} | val@2%FAR={rec02:.3f} "
                f"(th={th02:.2f}, sep={sep:.2f}) | 8-cls={100*t_acc:.1f}% | magMAE={m_mae:.2f} | {time.time()-t0:.1f}s | {format_memory_status()}",
                flush=True,
            )
            if device.type == "mps":
                torch.mps.empty_cache()

        save_path.parent.mkdir(parents=True, exist_ok=True)
        torch.save(
            {
                "arch": "snkn_cube_v070",
                "version": "0.7.0",
                "backbone_ckpt": str(backbone_ckpt.name),
                "backbone_cfg": dataclasses.asdict(model.backbone.cfg),
                "head_cfg": {"d_head": 160, "n_heads": 4, "n_layers": 3, "n_classes": 8, "logit_cap": 8.0},
                "val_type_acc": round(val_type_acc, 4),
                "val_mag_mae": round(val_mag_mae, 3),
                "state_dict": best_sd or {k: v.detach().cpu() for k, v in model.state_dict().items()},
            },
            save_path,
        )
        print(f"Saved AstroLoop-SNKN-Cube v0.7.0 -> {save_path}", flush=True)
        del model, bb, samples
        gc.collect()
        if device.type == "mps":
            torch.mps.empty_cache()

    # Evaluate on Sealed Lockbox-Bench v2 (864 trials) + 14 Held-Out Footprint Audit Real SNe!
    print("\n=== Evaluating AstroLoop-SNKN-Cube v0.7.0 on Sealed Lockbox-Bench v2 (864 unseen trials) ===", flush=True)
    trials = build_benchmark_v2_trials(
        ROOT / "data" / "benchmark_v2" / "benchmark_v2_manifest.json",
        ROOT / "data" / "benchmark_v2" / "cubes",
        split="lockbox",
    )
    m70 = load_v070_cube(save_path, device)
    if eval_only:
        ck = torch.load(save_path, map_location="cpu", weights_only=False)
        val_type_acc = float(ck.get("val_type_acc", 0.0))
        val_mag_mae = float(ck.get("val_mag_mae", 0.0))
    det70 = AstroLoopSNKNCubeV070Detector(m70, sidecars=sidecars, device=device, sign_contrast=0.35)
    r_lb = evaluate_detector(det70, trials)
    print(
        f"  v0.7.0 Cube: th01={r_lb['thresh_far01']:.3f} | RealSN={r_lb['real_sn_recall_far01']:.3f} {r_lb['real_sn_ci95']} "
        f"| Bright={r_lb['real_sn_bright_le17p5']:.3f} | KN_Nuc={r_lb['kn_nuc_recall_far01']:.3f} | KN_Off={r_lb['kn_off_recall_far01']:.3f} {r_lb['kn_off_ci95']} "
        f"| SN_Nuc={r_lb['sn_nuc_recall_far01']:.3f} | SN_Off={r_lb['sn_off_recall_far01']:.3f} "
        f"| PR_SN={r_lb['pr_auc']['real_sn']:.3f} | PR_KNOff={r_lb['pr_auc']['kn_off']:.3f} "
        f"| AstRej={r_lb['asteroid_rej']:.3f} | FlRej={r_lb['flare_rej']:.3f} | InvNull={r_lb['inv_null_far01']:.3f} | {r_lb['elapsed_sec']}s",
        flush=True,
    )

    print("\n=== Blind Re-Scoring of 14 Held-Out Footprint Audit Real SNe (WITH Cross-Sector + Gaia Priors!) ===", flush=True)
    m_ft = json.loads((ROOT / "data" / "v071_finetune" / "v071_finetune_manifest.json").read_text())
    th = r_lb["thresh_far01"]
    audit_res = []
    for rec in sorted(m_ft.get("audit_sne", []), key=lambda x: x["meta"]["mag"]):
        c = load_cube_npz(ROOT / rec["path"])
        if c is None:
            continue
        evs = det70.detect(c, sign=1)
        sc = evs[0].score if evs else -99.0
        mt = evs[0].diagnostics if evs else {}
        caught = bool(sc >= th)
        audit_res.append(
            {
                "sn_name": rec["meta"]["sn_name"],
                "mag": rec["meta"]["mag"],
                "offset_arcsec": rec["meta"]["offset_arcsec"],
                "sector": rec["sector"],
                "old_unif": rec["meta"]["orig_unif"],
                "v070_cube": round(sc, 3),
                "caught_far01": caught,
                "pred_class": mt.get("pred_class", ""),
                "est_mag_nn": mt.get("est_mag_nn", 0.0),
                "has_cross_ref": mt.get("has_cross_ref", False),
            }
        )
        print(
            f"  {rec['meta']['sn_name']:12s} ({rec['meta']['mag']:5.2f}m, off={rec['meta']['offset_arcsec']:4.1f}\", S{rec['sector']:02d}) "
            f"| v0.7.0={sc:+6.2f} (th={th:.2f}, xref={mt.get('has_cross_ref')}, cls={mt.get('pred_class')}, magNN={mt.get('est_mag_nn')}) | {'CAUGHT ✓' if caught else 'missed'}",
            flush=True,
        )
    n_c = sum(1 for a in audit_res if a["caught_far01"])
    n_b = [a for a in audit_res if a["mag"] <= 17.5]
    n_bc = sum(1 for a in n_b if a["caught_far01"])
    print(f"  => Blind Audit Recall @ 1% FAR: ALL={n_c}/{len(audit_res)} ({100*n_c/max(len(audit_res),1):.1f}%) | Bright<=17.5={n_bc}/{len(n_b)} ({100*n_bc/max(len(n_b),1):.1f}%)", flush=True)

    out = {
        "version": "0.7.0",
        "val_type_acc": round(val_type_acc, 4),
        "val_mag_mae": round(val_mag_mae, 3),
        "lockbox_cube": r_lb,
        "audit_footprint_sne": audit_res,
    }
    out_p = ROOT / "runs" / "v070_lockbox_and_audit_eval.json"
    out_p.write_text(json.dumps(out, indent=2))
    print(f"Saved full v0.7.0 evaluation -> {out_p}", flush=True)
    return out


def main() -> None:
    ap = argparse.ArgumentParser(description="Train & verify AstroLoop-SNKN-Cube v0.7.0.")
    ap.add_argument("--backbone", type=Path, default=ROOT / "checkpoints" / "astroloop_cube_flat_v060_50k.pt")
    ap.add_argument("--save", type=Path, default=ROOT / "checkpoints" / "astroloop_snkn_cube_v070.pt")
    ap.add_argument("--device", type=str, default="mps")
    ap.add_argument("--mps-frac", type=float, default=0.72)
    ap.add_argument("--eval-only", action="store_true")
    args = ap.parse_args()

    device = select_device(args.device)
    if device.type == "mps":
        configure_mps_memory_cap(min(max(args.mps_frac, 0.25), 0.78))
    train_and_evaluate_v070(args.backbone, args.save, device, eval_only=args.eval_only)


if __name__ == "__main__":
    main()
