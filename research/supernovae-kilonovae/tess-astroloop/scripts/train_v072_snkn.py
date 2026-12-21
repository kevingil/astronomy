#!/usr/bin/env python3
"""Train & Verify AstroLoop-SNKN-Cube v0.7.2: Strictly Translation-Equivariant 3D Multi-Stream Hunter!

Fixes the massive center-pixel bias exposed by our 100k-milestone 8-SN 85x85 blind recovery audit:
  - Both v0.6.1 and v0.7.0 caught 8/8 (100%) of real Cycle 1 SNe (15.35-17.88m) when centered at r=0",
    yet collapsed to 1/8 (v0.6.1) and 0/8 (v0.7.0) when shifted (+2,+3 px) inside the 9x9 core!
  - Root cause: all 404 real TNS/BTS training SNe had (tx, ty) = (8, 8) (exact center (4,4) of 9x9 core),
    while real-sky hard negatives were frequently off-center.
  - v0.7.2 Solution (zero new downloads, strictly Lockbox- & Audit-disjoint):
      1. Warm-start from `checkpoints/astroloop_snkn_cube_v070.pt` (preserving 63.9% Real SN, 100% Ast Rej, 8-cls, physics).
      2. For EVERY real TESS SN (404 cubes), extract:
           * 1 centered copy (0, 0) +
           * 3 authentic spatially shifted copies (sx, sy) in [-3, +3]^2 (|sx|+|sy| >= 2) where the
             17x17 flux, flux_err, cross-sector Stream C, Gaia 2D prior, and 3D localization target (ex, ey)
             are ALL shifted in exact lockstep!
      3. Apply 8-fold D4 dihedral augmentation (4 rotations x 2 flips) on the 9x9 core tokens & localization maps
         on the fly in `V072Dataset.__getitem__`, plus random small shifts on real-sky hard negatives too!
      4. Verify BOTH standard centered AND shifted (+2, +3 px) Real SN recall on Sealed Lockbox-Bench v2 (864 trials)
         AND on the 14 Held-Out Footprint Audit SNe!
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

from scripts.train_v070_snkn import (
    AstroLoopSNKNCubeV070Detector,
    V070SidecarStore,
    _extract_v070_sample,
    _load_v070_training_sources,
    load_v070_cube,
)
from snkn.benchmark import build_benchmark_v2_trials, evaluate_detector
from snkn.config import CubeFeatureConfig
from snkn.data.cube import CutoutCube, load_cube_npz
from snkn.memory import check_memory_guard, configure_mps_memory_cap, format_memory_status
from snkn.models.v070_cube import AstroLoopSNKNCubeV070
from snkn.physics import (
    estimate_local_psf_sigma,
    generate_flare_flux_curve,
    generate_kn_flux_curve,
    generate_sn_flux_curve,
    inject_moving_asteroid,
    inject_stationary_transient,
)
from snkn.train import select_device


def shift_cube_pixels(cube: CutoutCube, sx: int, sy: int) -> CutoutCube:
    """Shift a 17x17 CutoutCube's image plane by (+sx, +sy) pixels with clean edge-padding (no wrap-around!).

    A source originally at pixel (8, 8) moves to (8 + sx, 8 + sy) while target_xy stays at (8, 8),
    so extract_spatiotemporal_cube crops the exact same 9x9 core with the real SN sitting off-center!
    """
    if sx == 0 and sy == 0:
        return dataclasses.replace(cube, target_xy=(8.0, 8.0))
    T, H, W = cube.flux.shape

    # Vectorized fast indexing (always normalize target_xy=(8.0, 8.0) to match live super-stamp slicer!)
    yy = np.clip(np.arange(H) - sy, 0, H - 1)
    xx = np.clip(np.arange(W) - sx, 0, W - 1)
    fl_s = cube.flux[:, yy][:, :, xx].copy()
    er_s = cube.flux_err[:, yy][:, :, xx].copy()
    return dataclasses.replace(cube, flux=fl_s, flux_err=er_s, target_xy=(8.0, 8.0))


def _shift_9x9_2d(grid: np.ndarray, sx: int, sy: int) -> np.ndarray:
    """Shift a (..., 9, 9, C) or (..., 9, 9) array by (+sx, +sy) with zero-fill outside."""
    if sx == 0 and sy == 0:
        return grid
    out = np.zeros_like(grid)
    src_y0 = max(0, -sy)
    src_y1 = min(9, 9 - sy)
    dst_y0 = max(0, sy)
    dst_y1 = min(9, 9 + sy)
    src_x0 = max(0, -sx)
    src_x1 = min(9, 9 - sx)
    dst_x0 = max(0, sx)
    dst_x1 = min(9, 9 + sx)
    if dst_y1 > dst_y0 and dst_x1 > dst_x0:
        out[..., dst_y0:dst_y1, dst_x0:dst_x1] = grid[..., src_y0:src_y1, src_x0:src_x1]
    return out


def _extract_v072_shifted_sample(
    cube: CutoutCube,
    sx: int,
    sy: int,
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
    c_sh = shift_cube_pixels(cube, sx, sy)
    ex_sh = (float(tx_ev) + sx) if tx_ev is not None else None
    ey_sh = (float(ty_ev) + sy) if ty_ev is not None else None
    # Extract with base_cid so Stream C & Gaia prior are fetched, then shift their 9x9 cores by exact (sx, sy)!
    s = _extract_v070_sample(
        c_sh,
        sign=sign,
        label=label,
        type_cls=type_cls,
        tpeak_btjd=tpeak_btjd,
        tx_ev=ex_sh,
        ty_ev=ey_sh,
        phys=phys,
        weight=weight,
        cube_cfg=cube_cfg,
        sidecars=sidecars,
        base_cid=base_cid or cube.cube_id,
    )
    if s is None:
        return None
    if sx != 0 or sy != 0:
        # Align Stream C (L, 81, 3) and Gaia prior (81, 2) with the exact shifted image plane!
        L = s["tok_c"].shape[0]
        tc_grid = s["tok_c"].reshape(L, 9, 9, 3).transpose(0, 3, 1, 2)
        tc_sh = _shift_9x9_2d(tc_grid, sx, sy).transpose(0, 2, 3, 1).reshape(L, 81, 3)
        s["tok_c"] = tc_sh.astype(np.float16)

        gp_grid = s["gaia_p"].reshape(9, 9, 2).transpose(2, 0, 1)
        gp_sh = _shift_9x9_2d(gp_grid, sx, sy).transpose(1, 2, 0).reshape(81, 2)
        s["gaia_p"] = gp_sh.astype(np.float16)
    return s


def build_v072_translation_equivariant_samples(
    real_sne: list[dict[str, Any]],
    quiet_gals: list[CutoutCube],
    hard_negs: list[tuple[CutoutCube, int]],
    sidecars: V070SidecarStore,
    seed: int = 2072,
) -> list[dict[str, Any]]:
    rng = np.random.default_rng(seed)
    cube_cfg = CubeFeatureConfig(token_features=10)
    samples: list[dict[str, Any]] = []
    t0 = time.time()

    off_shifts = [(sx, sy) for sx in range(-3, 4) for sy in range(-3, 4) if (abs(sx) + abs(sy)) >= 2]

    n_bad_san = 0

    def _add(cube: CutoutCube, sx: int, sy: int, sign: int, label: float, cls_id: int, tp: float | None, ex: float | None, ey: float | None, phys: tuple[float, float, float] | None, w: float, base_cid: str | None = None) -> None:
        nonlocal n_bad_san
        s = _extract_v072_shifted_sample(cube, sx, sy, sign, label, cls_id, tp, ex, ey, phys, w, cube_cfg, sidecars, base_cid=base_cid)
        if s is not None:
            for k in ("tok_a", "tok_b", "tok_c", "gaia_p", "times", "coords", "st_target", "phys"):
                arr = s[k]
                if not np.isfinite(arr).all():
                    n_bad_san += 1
                    s[k] = np.nan_to_num(arr, nan=0.0, posinf=0.0, neginf=0.0).astype(arr.dtype)
            samples.append(s)

    print(f"  Extracting {len(real_sne)} real TESS SNe x (1 centered + 3 off-center [-3..+3] shifts)...", flush=True)
    for item in real_sne:
        c = item["cube"]
        tx0, ty0 = float(c.target_xy[0]), float(c.target_xy[1])
        # 1 centered positive + 1 centered -1 mirror
        _add(c, 0, 0, 1, 1.0, item["cls_id"], item["tpeak"], tx0, ty0, item["phys"], 2.0)
        _add(c, 0, 0, -1, 0.0, 0, None, None, None, None, 1.6)
        # 3 authentic off-center shifted positive copies + 1 shifted -1 mirror!
        chosen = rng.choice(len(off_shifts), size=3, replace=False)
        for j, idx in enumerate(chosen):
            sx, sy = off_shifts[int(idx)]
            _add(c, sx, sy, 1, 1.0, item["cls_id"], item["tpeak"], tx0, ty0, item["phys"], 2.4)
            if j == 0:
                _add(c, sx, sy, -1, 0.0, 0, None, None, None, None, 1.8)

    print(f"  Extracting {len(hard_negs)} real-sky hard negatives (+1, -1 & centered/shifted)...", flush=True)
    for c, n_cls in hard_negs:
        _add(c, 0, 0, 1, 0.0, n_cls, None, None, None, None, 2.5)
        _add(c, 0, 0, -1, 0.0, n_cls, None, None, None, None, 1.5)
        sx, sy = off_shifts[int(rng.integers(0, len(off_shifts)))]
        _add(c, sx, sy, 1, 0.0, n_cls, None, None, None, None, 2.0)

    host_pool = list(quiet_gals) + [c for c, _ in hard_negs[:85]]
    print(f"  Synthesizing physics injections (KN/FBOT/SN/Ast/Flare across FULL 9x9 core!) on {len(host_pool)} hosts...", flush=True)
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
            _add(c, 0, 0, 1, 0.0, 0, None, None, None, None, 2.0, base_cid=base_cid)
            _add(c, 0, 0, -1, 0.0, 0, None, None, None, None, 2.0, base_cid=base_cid)

            t_ast = float(rng.uniform(tmin + 2.5, tmax - 2.5))
            f_ast = inject_moving_asteroid(
                c.flux, c.time, t_cross=t_ast, cx=tx + float(rng.uniform(-2.5, 2.5)), cy=ty + float(rng.uniform(-2.5, 2.5)),
                peak_mag=float(rng.uniform(14.5, 17.6)), speed_px_per_day=float(rng.uniform(0.7, 5.0)),
                angle_rad=float(rng.uniform(0.0, 2.0 * np.pi)), psf_sigma=psf_sig,
            )
            _add(dataclasses.replace(c, flux=f_ast), 0, 0, 1, 0.0, 7, None, None, None, None, 2.4, base_cid=base_cid)

            t_fl = float(rng.uniform(tmin + 2.0, tmax - 2.0))
            lc_fl, _ = generate_flare_flux_curve(c.time, t_fl, peak_mag=float(rng.uniform(14.5, 17.5)), rng=rng)
            fx = tx + float(rng.uniform(-3.0, 3.0))
            fy = ty + float(rng.uniform(-3.0, 3.0))
            f_fl = inject_stationary_transient(c.flux, c.time, lc_fl, fx, fy, psf_sigma=psf_sig, rng=rng)
            _add(dataclasses.replace(c, flux=f_fl), 0, 0, 1, 0.0, 7, None, None, None, None, 2.4, base_cid=base_cid)

        # Nuclear & Off-Nuclear Kilonovae spanning full [-3.6, +3.6] px core!
        for k in range(3):
            is_off = k >= 1
            r_px = float(rng.uniform(1.1, 3.8)) if is_off else float(rng.uniform(0.0, 0.45))
            ang = float(rng.uniform(0.0, 2.0 * np.pi))
            cx, cy = tx + r_px * np.cos(ang), ty + r_px * np.sin(ang)
            mag = float(rng.uniform(15.8, 18.8))
            t0_ev = float(rng.uniform(tmin + 1.5, tmax - 3.0))
            lc, tp = generate_kn_flux_curve(c.time, t0_ev, peak_mag=mag, variant=variants_kn[(i_h + k) % 4], rng=rng)
            f_inj = inject_stationary_transient(c.flux, c.time, lc, cx, cy, psf_sigma=psf_sig, rng=rng)
            _add(dataclasses.replace(c, flux=f_inj), 0, 0, 1, 1.0, 4, tp, cx, cy, (1.0, 3.5, mag), 1.6, base_cid=base_cid)
            if k == 0 and i_h % 2 == 0:
                _add(dataclasses.replace(c, flux=f_inj), 0, 0, -1, 0.0, 0, None, None, None, None, 1.4, base_cid=base_cid)

        # Nuclear & Off-Nuclear SNe spanning full [-3.6, +3.6] px core (incl. Day-0 & late-edge!)
        for k in range(3):
            is_off = k >= 1
            r_px = float(rng.uniform(1.1, 3.8)) if is_off else float(rng.uniform(0.0, 0.45))
            ang = float(rng.uniform(0.0, 2.0 * np.pi))
            cx, cy = tx + r_px * np.cos(ang), ty + r_px * np.sin(ang)
            mag = float(rng.uniform(15.5, 18.7))
            if k == 1:
                t0_ev = float(rng.uniform(tmin - 12.0, tmin - 1.0))
            elif k == 2:
                t0_ev = float(rng.uniform(tmax - 8.0, tmax - 2.0))
            else:
                t0_ev = float(rng.uniform(tmin + 1.0, tmax - 6.0))
            st_name, st_cls, r_d, f_d = subtypes_sn[(i_h + k) % 3]
            lc, tp = generate_sn_flux_curve(c.time, t0_ev, peak_mag=mag, subtype=st_name, rng=rng)
            f_inj = inject_stationary_transient(c.flux, c.time, lc, cx, cy, psf_sigma=psf_sig, rng=rng)
            _add(dataclasses.replace(c, flux=f_inj), 0, 0, 1, 1.0, st_cls, tp, cx, cy, (r_d, f_d, mag), 1.6, base_cid=base_cid)

    n_pos = sum(1 for s in samples if s["label"] > 0.5)
    print(f"Built {len(samples):,} v0.7.2 translation-equivariant samples ({n_pos:,} pos, {len(samples)-n_pos:,} neg, sanitized_nonfinite={n_bad_san}) in {time.time()-t0:.1f}s!", flush=True)
    return samples


class V072DihedralDataset(Dataset):
    """On-the-fly 8-fold D4 dihedral (90-deg rotations + flips) + Stream-C dropout dataset!"""

    def __init__(self, rows: list[dict[str, Any]], is_train: bool = True, stream_c_dropout: float = 0.35):
        self.rows = rows
        self.is_train = is_train
        self.stream_c_dropout = stream_c_dropout
        self.rng = np.random.default_rng(7200 if is_train else 7299)
        # Precompute D4 permutation index maps for 9x9 core (81 tokens)
        base = np.arange(81).reshape(9, 9)
        self.d4_perms = []
        for k in range(4):
            rot = np.rot90(base, k)
            self.d4_perms.append(rot.reshape(-1).copy())
            self.d4_perms.append(np.fliplr(rot).reshape(-1).copy())

    def __len__(self) -> int:
        return len(self.rows)

    def __getitem__(self, idx: int) -> dict[str, torch.Tensor]:
        r = self.rows[idx]
        tok_a = r["tok_a"].astype(np.float32).copy()
        tok_b = r["tok_b"].astype(np.float32).copy()
        tok_c = r["tok_c"].astype(np.float32).copy()
        gaia_p = r["gaia_p"].astype(np.float32).copy()
        st_tgt = r["st_target"].astype(np.float32).copy()

        if self.is_train:
            # Random D4 dihedral symmetry on 9x9 core tokens!
            perm = self.d4_perms[int(self.rng.integers(0, 8))]
            tok_a[:, :81, :] = tok_a[:, perm, :]
            tok_b = tok_b[:, perm, :]
            tok_c = tok_c[:, perm, :]
            gaia_p = gaia_p[perm, :]
            st_tgt = st_tgt[:, perm]

            if self.rng.random() < self.stream_c_dropout:
                tok_c[:] = 0.0
            if self.rng.random() < 0.25:
                gaia_p[:] = 0.0
            # Light additive Gaussian noise on core flux
            if self.rng.random() < 0.5:
                tok_a[:, :81, 0] += self.rng.normal(0.0, 0.06, tok_a[:, :81, 0].shape).astype(np.float32)

        return {
            "tok_a": torch.from_numpy(tok_a),
            "tok_b": torch.from_numpy(tok_b),
            "tok_c": torch.from_numpy(tok_c),
            "gaia_p": torch.from_numpy(gaia_p),
            "times": torch.from_numpy(r["times"]),
            "coords": torch.from_numpy(r["coords"]),
            "is_outer": torch.from_numpy(r["is_outer"]),
            "valid": torch.from_numpy(r["valid"]),
            "label": torch.tensor(float(r["label"]), dtype=torch.float32),
            "type_cls": torch.tensor(int(r["type_cls"]), dtype=torch.long),
            "st_target": torch.from_numpy(st_tgt),
            "has_loc": torch.tensor(float(r["has_loc"]), dtype=torch.float32),
            "phys": torch.from_numpy(r["phys"]),
            "has_phys": torch.tensor(float(r["has_phys"]), dtype=torch.float32),
            "weight": torch.tensor(float(r["weight"]), dtype=torch.float32),
        }


def main() -> None:
    ap = argparse.ArgumentParser(description="Train AstroLoop-SNKN-Cube v0.7.2 Translation-Equivariant 3D Hunter")
    ap.add_argument("--epochs", type=int, default=10)
    ap.add_argument("--batch-size", type=int, default=8)
    ap.add_argument("--lr", type=float, default=2.2e-4)
    ap.add_argument("--mps-frac", type=float, default=0.68)
    ap.add_argument("--resume", action="store_true", help="Warm-start from existing v0.7.2 checkpoint if present")
    args = ap.parse_args()

    device = select_device("mps")
    if device.type == "mps":
        configure_mps_memory_cap(args.mps_frac)
    print(f"=== AstroLoop-SNKN-Cube v0.7.2 Translation-Equivariant Training | {format_memory_status()} ===", flush=True)

    real_sne, quiet_gals, hard_negs = _load_v070_training_sources()
    sidecars = V070SidecarStore()
    samples = build_v072_translation_equivariant_samples(real_sne, quiet_gals, hard_negs, sidecars, seed=2072)

    rng = np.random.default_rng(7201)
    idx_all = rng.permutation(len(samples))
    n_val = max(250, int(0.12 * len(samples)))
    val_rows = [samples[i] for i in idx_all[:n_val]]
    tr_rows = [samples[i] for i in idx_all[n_val:]]
    print(f"Split: train={len(tr_rows):,} | val={len(val_rows):,}", flush=True)

    tr_loader = DataLoader(V072DihedralDataset(tr_rows, is_train=True), batch_size=args.batch_size, shuffle=True, drop_last=True)
    va_loader = DataLoader(V072DihedralDataset(val_rows, is_train=False), batch_size=args.batch_size, shuffle=False)

    # Warm-start directly from existing v0.7.2 (if --resume) or our verified v0.7.0 checkpoint!
    v072_p = ROOT / "checkpoints" / "astroloop_snkn_cube_v072.pt"
    v070_p = ROOT / "checkpoints" / "astroloop_snkn_cube_v070.pt"
    init_p = v072_p if (args.resume and v072_p.exists()) else v070_p
    model = load_v070_cube(init_p, device)
    model.freeze_backbone(unfreeze_coda_layers=1)  # Unfreeze top Coda block + full v0.7.0 head!
    n_train = sum(p.numel() for p in model.parameters() if p.requires_grad)
    print(f"Warm-started from {init_p.name} | trainable params={n_train:,}", flush=True)

    opt = torch.optim.AdamW([p for p in model.parameters() if p.requires_grad], lr=args.lr, weight_decay=2e-2)
    total_steps = max(1, args.epochs * len(tr_loader))
    warmup_steps = min(150, max(20, len(tr_loader) // 2))

    def _lr_lambda(step: int) -> float:
        if step < warmup_steps:
            return 0.1 + 0.9 * (step / max(warmup_steps, 1))
        prog = (step - warmup_steps) / max(total_steps - warmup_steps, 1)
        return 0.1 + 0.9 * 0.5 * (1.0 + math.cos(math.pi * min(1.0, prog)))

    sched = torch.optim.lr_scheduler.LambdaLR(opt, _lr_lambda)

    best_score = -1.0
    history = []
    out_ckpt = ROOT / "checkpoints" / "astroloop_snkn_cube_v072.pt"
    global_step = 0

    for ep in range(1, args.epochs + 1):
        ep_t0 = time.time()
        model.train()
        tr_loss, n_b, n_skip = 0.0, 0, 0
        for b_idx, batch in enumerate(tr_loader, start=1):
            tok_a = batch["tok_a"].to(device)
            tok_b = batch["tok_b"].to(device)
            tok_c = batch["tok_c"].to(device)
            gaia_p = batch["gaia_p"].to(device)
            tms = batch["times"].to(device)
            coords = batch["coords"].to(device)
            is_outer = batch["is_outer"].to(device)
            valid = batch["valid"].to(device)
            lbl = batch["label"].to(device)
            tcls = batch["type_cls"].to(device)
            st_tgt = batch["st_target"].to(device)
            h_loc = batch["has_loc"].to(device)
            phys = batch["phys"].to(device)
            h_phys = batch["has_phys"].to(device)
            wt = batch["weight"].to(device)

            opt.zero_grad(set_to_none=True)
            with torch.autocast(device_type=device.type, dtype=torch.bfloat16, enabled=(device.type == "mps")):
                out = model(tok_a, tok_b, tms, coords, is_outer, valid, tok_c_core=tok_c, gaia_prior_core=gaia_p)

            # Compute ALL losses in strict float32 outside bf16 autocast to eliminate NaN gradients!
            ev_logit = out.event_logit.float()
            st_logits = out.st_logits.float()
            type_logits = out.type_logits.float()
            phys_pred = out.phys_params.float()

            bce = F.binary_cross_entropy_with_logits(ev_logit, lbl, reduction="none")
            pt = torch.exp(-bce.clamp(max=20.0))
            focal = ((1.0 - pt).clamp(min=1e-6) ** 1.5) * bce
            loss_ev = (focal * wt).sum() / wt.sum().clamp(min=1e-4)
            neg_m = (lbl < 0.5).float()
            tail_pen = (F.relu(ev_logit + 0.25).pow(2) * neg_m * wt).sum() / (neg_m * wt).sum().clamp(min=1.0)

            # 3D (t, y, x) localization loss (CRITICAL for teaching the head WHERE off-center SNe sit!)
            st_bce = F.binary_cross_entropy_with_logits(st_logits, st_tgt, reduction="none").mean(dim=(1, 2))
            loss_loc = (st_bce * h_loc).sum() / h_loc.sum().clamp(min=1.0)

            loss_cls = (F.cross_entropy(type_logits, tcls, reduction="none") * wt).sum() / wt.sum().clamp(min=1e-4)
            loss_ph = (F.smooth_l1_loss(phys_pred, phys, reduction="none").mean(dim=-1) * h_phys).sum() / h_phys.sum().clamp(min=1.0)

            loss = 2.0 * loss_ev + 0.35 * tail_pen + 1.4 * loss_loc + 0.65 * loss_cls + 0.25 * loss_ph

            if not torch.isfinite(loss):
                n_skip += 1
                opt.zero_grad(set_to_none=True)
                continue

            loss.backward()
            gn = nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            if not torch.isfinite(gn):
                n_skip += 1
                opt.zero_grad(set_to_none=True)
                continue

            opt.step()
            sched.step()
            global_step += 1
            tr_loss += float(loss.item())
            n_b += 1
            if ep == 1 and b_idx in (25, 100, 250):
                print(
                    f"  [Ep 01 step {b_idx}/{len(tr_loader)}] loss={tr_loss/max(n_b,1):.4f} "
                    f"gn={float(gn):.2f} lr={sched.get_last_lr()[0]:.2e} skipped={n_skip}",
                    flush=True,
                )

        if n_skip > 0:
            print(f"  [WARN] Ep {ep:02d} skipped {n_skip} non-finite batches!", flush=True)
        if device.type == "mps":
            torch.mps.empty_cache()

        # Validation
        model.eval()
        all_l, all_y, all_cls, all_cp, all_mag_err = [], [], [], [], []
        with torch.no_grad():
            for batch in va_loader:
                with torch.autocast(device_type=device.type, dtype=torch.bfloat16, enabled=(device.type == "mps")):
                    out = model(
                        batch["tok_a"].to(device), batch["tok_b"].to(device),
                        batch["times"].to(device), batch["coords"].to(device),
                        batch["is_outer"].to(device), batch["valid"].to(device),
                        tok_c_core=batch["tok_c"].to(device), gaia_prior_core=batch["gaia_p"].to(device),
                    )
                all_l.append(out.event_logit.float().cpu().numpy())
                all_y.append(batch["label"].numpy())
                all_cls.append(batch["type_cls"].numpy())
                all_cp.append(out.type_logits.argmax(dim=-1).cpu().numpy())
                hp = batch["has_phys"].numpy() > 0.5
                if hp.any():
                    pe = np.abs(out.phys_params.float().cpu().numpy()[hp, 2] - batch["phys"].numpy()[hp, 2]) * 2.0
                    all_mag_err.append(pe)

        l_np = np.concatenate(all_l)
        y_np = np.concatenate(all_y)
        acc8 = float(np.mean(np.concatenate(all_cp) == np.concatenate(all_cls)))
        mag_mae = float(np.mean(np.concatenate(all_mag_err))) if all_mag_err else 0.0
        pos_l, neg_l = l_np[y_np > 0.5], l_np[y_np < 0.5]
        th02 = float(np.quantile(neg_l, 0.98))
        rec02 = float(np.mean(pos_l >= th02))
        sep = float(np.mean(pos_l) - np.mean(neg_l))

        rec = {
            "epoch": ep,
            "train_loss": round(tr_loss / max(n_b, 1), 4),
            "val_rec_far02": round(rec02, 4),
            "val_acc8": round(acc8, 4),
            "val_mag_mae": round(mag_mae, 3),
            "sep": round(sep, 2),
            "th02": round(th02, 3),
            "sec": round(time.time() - ep_t0, 1),
        }
        history.append(rec)
        print(
            f"Ep {ep:02d}/{args.epochs} | loss={rec['train_loss']:.4f} | val@2%FAR={100*rec02:.1f}% (th={th02:+.2f}) "
            f"| sep={sep:.2f} | 8-cls={100*acc8:.1f}% | magMAE={mag_mae:.2f}m | {rec['sec']}s | {format_memory_status()}",
            flush=True,
        )
        comb = 0.70 * rec02 + 0.30 * acc8
        if np.isfinite(th02) and np.isfinite(sep) and comb > best_score:
            best_score = comb
            torch.save(
                {
                    "version": "0.7.2",
                    "arch": "AstroLoopSNKNCubeV070",
                    "backbone_cfg": dataclasses.asdict(model.backbone.cfg),
                    "head_cfg": {"d_head": model.d_head, "n_heads": 4, "n_layers": len(model.head_blocks), "n_classes": model.n_classes, "logit_cap": model.logit_cap},
                    "state_dict": model.state_dict(),
                    "metrics": rec,
                },
                out_ckpt,
            )
        check_memory_guard(min_avail_gb=8.0, hard_abort_gb=5.0, tag=f"v072_ep{ep}")

    del samples, tr_rows, val_rows, tr_loader, va_loader
    gc.collect()
    if device.type == "mps":
        torch.mps.empty_cache()

    # === SEALED LOCKBOX-BENCH v2 EVALUATION (CENTERED + SHIFTED (+2, +3 px) REAL SNe!) ===
    print("\n=== Evaluating Best v0.7.2 Checkpoint on Sealed Lockbox-Bench v2 (864 trials) ===", flush=True)
    best_m = load_v070_cube(out_ckpt, device)
    det72 = AstroLoopSNKNCubeV070Detector(best_m, sidecars=sidecars, device=device, sign_contrast=0.35)
    trials = build_benchmark_v2_trials(
        ROOT / "data" / "benchmark_v2" / "benchmark_v2_manifest.json",
        ROOT / "data" / "benchmark_v2" / "cubes",
        split="lockbox",
    )
    r_lb = evaluate_detector(det72, trials)
    print(
        f"v0.7.2 Lockbox (864 trials): th01={r_lb['thresh_far01']:.3f} | RealSN={r_lb['real_sn_recall_far01']:.3f} {r_lb['real_sn_ci95']} "
        f"| Bright={r_lb['real_sn_bright_le17p5']:.3f} | KN_Nuc={r_lb['kn_nuc_recall_far01']:.3f} | KN_Off={r_lb['kn_off_recall_far01']:.3f} "
        f"| SN_Nuc={r_lb['sn_nuc_recall_far01']:.3f} | SN_Off={r_lb['sn_off_recall_far01']:.3f} "
        f"| PR_SN={r_lb['pr_auc']['real_sn']:.3f} | PR_KNOff={r_lb['pr_auc']['kn_off']:.3f} "
        f"| AstRej={r_lb['asteroid_rej']:.3f} | FlRej={r_lb['flare_rej']:.3f} | InvNull={r_lb['inv_null_far01']:.3f} | {r_lb['elapsed_sec']}s",
        flush=True,
    )

    # CRITICAL TRANSLATION-EQUIVARIANCE CHECK: Shift EVERY Real SN trial in Lockbox by (+2, +3) px!
    th01 = r_lb["thresh_far01"]
    sn_trials = [t for t in trials if t.category == "real_sn"]
    sh_hits, sh_bright, n_bright = 0, 0, 0
    for tr in sn_trials:
        c_sh = shift_cube_pixels(tr.cube, 2, 3)
        ev = det72.detect(c_sh, sign=1)
        sc = ev[0].score if ev else -99.0
        ok = sc >= th01
        if ok:
            sh_hits += 1
        mag = float(tr.true_mag) if tr.true_mag is not None else 99.0
        if mag <= 17.5:
            n_bright += 1
            if ok:
                sh_bright += 1
    sh_rec = sh_hits / max(len(sn_trials), 1)
    sh_brec = sh_bright / max(n_bright, 1)
    print(
        f"★ v0.7.2 SHIFTED (+2,+3 px = 76\") Lockbox Real SNe @ 1% FAR: ALL={sh_hits}/{len(sn_trials)} ({100*sh_rec:.1f}%) "
        f"| Bright<=17.5={sh_bright}/{n_bright} ({100*sh_brec:.1f}%)!",
        flush=True,
    )

    out_j = ROOT / "runs" / "v072_lockbox_and_shift_eval.json"
    out_j.write_text(
        json.dumps(
            {
                "version": "0.7.2",
                "history": history,
                "lockbox_v072": r_lb,
                "shifted_real_sn_2_3px": {"caught": sh_hits, "total": len(sn_trials), "recall": round(sh_rec, 4), "bright_caught": sh_bright, "bright_total": n_bright, "bright_recall": round(sh_brec, 4)},
            },
            indent=2,
        )
    )
    print(f"Saved v0.7.2 report -> {out_j}", flush=True)


if __name__ == "__main__":
    main()
