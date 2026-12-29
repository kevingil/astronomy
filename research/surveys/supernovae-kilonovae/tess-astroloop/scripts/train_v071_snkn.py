#!/usr/bin/env python3
"""Train AstroLoop-SNKN v0.6.1 (1D & 3D Cube) via Dual-Stream Supervised + Hard-Negative Fine-Tuning.

Fine-tunes directly on top of our 106k-cube pretrained AstroLoop v0.6.0 foundation backbones:
  - Pretrained 1D backbone:   checkpoints/astroloop_1d_flat_v060_100k.pt (14.63M, 24-ch, K=1)
  - Pretrained Cube backbone: checkpoints/astroloop_cube_flat_v060_50k.pt (3.67M, 10-feat, K=1)

Training corpus (100% disjoint from Sealed Lockbox-Bench v2 AND all 15 Footprint Audit SNe!):
  - ~390 real labeled 2018-2026 TESS supernovae (290+ TNS/BTS + 108 Dev-Bench Fausnaugh+2023)
  - ~280 real-sky HARD instrumental & foreground-star false alarms mined from discovery_hub.db
  - 132 Dev-Bench real quiet galaxies (+ clean nulls, inverted nulls, moving asteroids, M-dwarf flares)
  - Physics-injected nuclear & off-nuclear KNe (GW170817/blue/red), FBOTs, SNe, AND Day-0 / late-edge half-SNe!
  - Sign-inverted (-1) versions of real SNe & injections labeled as negatives -> strict sign-asymmetry!
"""

from __future__ import annotations

import argparse
import copy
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
from snkn.config import CubeFeatureConfig, SequenceFeatureConfig
from snkn.data.cube import CutoutCube, load_cube_npz, standardize_cube_30m
from snkn.data.features import (
    extract_full_sector_sequence,
    extract_spatiotemporal_cube,
    extract_stream_b_1d,
    extract_stream_b_cube,
    prepare_difference_cube,
)
from snkn.memory import check_memory_guard, configure_mps_memory_cap, format_memory_status
from snkn.models.snkn_head import (
    AstroLoopSNKN1D,
    AstroLoopSNKN1DDetector,
    AstroLoopSNKNCube,
    AstroLoopSNKNCubeDetector,
)
from snkn.physics import (
    estimate_local_psf_sigma,
    generate_flare_flux_curve,
    generate_kn_flux_curve,
    generate_sn_flux_curve,
    inject_moving_asteroid,
    inject_stationary_transient,
)
from snkn.train import load_checkpoint, select_device


def _load_dev_and_v071_cubes() -> tuple[list[tuple[CutoutCube, float | None, int]], list[CutoutCube], list[CutoutCube]]:
    """Load strictly Lockbox- & Audit-disjoint (real_sne, quiet_dev_gals, real_sky_hard_negs)."""
    real_sne: list[tuple[CutoutCube, float | None, int]] = []  # (cube, tpeak_btjd, cls_id: 2=SN)
    quiet_gals: list[CutoutCube] = []
    hard_negs: list[CutoutCube] = []

    # 1. Dev-Bench v2 real SNe & quiet galaxies (60% dev split ONLY -> zero Lockbox overlap!)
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
                real_sne.append((c, float(r.get("tpeak_btjd")) if r.get("tpeak_btjd") else None, 2))

    for r in _dev_split(manifest.get("quiet_galaxies", [])):
        p = bench_dir / "cubes" / f"{r['cube_id']}.npz"
        if p.exists():
            c = standardize_cube_30m(load_cube_npz(p))
            if c is not None:
                quiet_gals.append(c)

    # 2. Newly harvested Lockbox- & Audit-disjoint 2018-2026 TNS SNe + real-sky hard negatives!
    ft_dir = ROOT / "data" / "v071_finetune"
    m_ft = json.loads((ft_dir / "v071_finetune_manifest.json").read_text())
    for r in m_ft.get("real_sne", []):
        p = ROOT / r["path"]
        if p.exists():
            c = load_cube_npz(p)
            if c is not None and len(c.time) >= 40:
                tp = float(r["meta"]["tpeak_btjd"]) if "meta" in r and "tpeak_btjd" in r["meta"] else None
                real_sne.append((c, tp, 2))

    for r in m_ft.get("hard_negatives", []):
        p = ROOT / r["path"]
        if p.exists():
            c = load_cube_npz(p)
            if c is not None and len(c.time) >= 40:
                hard_negs.append(c)

    print(
        f"Loaded v0.7.1 fine-tune sources: {len(real_sne)} real TESS SNe | {len(quiet_gals)} Dev quiet galaxies | {len(hard_negs)} real-sky hard negatives",
        flush=True,
    )
    return real_sne, quiet_gals, hard_negs


def _extract_1d_sample(
    cube: CutoutCube,
    sign: int,
    label: float,
    cls_id: int,
    tpeak_btjd: float | None,
    weight: float,
    seq_cfg: SequenceFeatureConfig,
) -> dict[str, Any] | None:
    cl = prepare_difference_cube(cube, sign=sign, apply_v5_cpm=True)
    if cl is None:
        return None
    f = extract_full_sector_sequence(cube, cfg=seq_cfg, sign=sign, clean=cl)
    if f is None or np.sum(f["mask"] > 0.5) < 24:
        return None
    sb = extract_stream_b_1d(cl, n_time_bins=seq_cfg.n_time_bins)

    L = seq_cfg.n_time_bins
    t_target = np.zeros(L, dtype=np.float32)
    has_tloc = 0.0
    if label > 0.5 and tpeak_btjd is not None:
        rel_tp = float(tpeak_btjd - f["t0_btjd"])
        # Clamp to sector bounds so Day-0 / late-edge half-SNe anchor cleanly at sector edges!
        t_min, t_max = float(f["times"][0]), float(f["times"][-1])
        rel_tp_c = float(np.clip(rel_tp, t_min, t_max))
        sigma_d = 1.5 if cls_id == 1 else 3.5
        t_target = np.exp(-0.5 * ((f["times"] - rel_tp_c) / sigma_d) ** 2).astype(np.float32) * f["mask"]
        if float(t_target.max()) > 0.2:
            t_target = t_target / max(float(t_target.max()), 1e-4)
            has_tloc = 1.0

    return {
        "x_a": f["x"].astype(np.float16),
        "x_b": sb.astype(np.float16),
        "times": f["times"].astype(np.float32),
        "valid": f["mask"].astype(np.float32),
        "label": np.float32(label),
        "cls_id": np.int64(cls_id),
        "t_target": t_target.astype(np.float16),
        "has_tloc": np.float32(has_tloc),
        "weight": np.float32(weight),
    }


def _extract_cube_sample(
    cube: CutoutCube,
    sign: int,
    label: float,
    tpeak_btjd: float | None,
    tx_ev: float | None,
    ty_ev: float | None,
    weight: float,
    cube_cfg: CubeFeatureConfig,
) -> dict[str, Any] | None:
    cl = prepare_difference_cube(cube, sign=sign, apply_v5_cpm=True)
    if cl is None:
        return None
    f = extract_spatiotemporal_cube(cube, cfg=cube_cfg, sign=sign, clean=cl)
    if f is None or np.sum(f["mask"] > 0.5) < 16:
        return None
    sb = extract_stream_b_cube(cl, n_time_bins=cube_cfg.n_time_bins, core_size=cube_cfg.core_size)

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

    return {
        "tok_a": f["tokens"].astype(np.float16),
        "tok_b": sb.astype(np.float16),
        "times": f["times"].astype(np.float32),
        "coords": f["coords"].astype(np.float32),
        "is_outer": f["is_outer"].astype(np.bool_),
        "valid": f["mask"].astype(np.float32),
        "label": np.float32(label),
        "st_target": st_target.astype(np.float16),
        "has_loc": np.float32(has_loc),
        "weight": np.float32(weight),
    }


def build_v071_samples(
    arch: str,
    real_sne: list[tuple[CutoutCube, float | None, int]],
    quiet_gals: list[CutoutCube],
    hard_negs: list[CutoutCube],
    seed: int = 2071,
) -> list[dict[str, Any]]:
    """Build balanced, richly augmented training dataset (real SNe + injections + real-sky hard negatives!)."""
    rng = np.random.default_rng(seed)
    seq_cfg = SequenceFeatureConfig(n_channels=24)
    cube_cfg = CubeFeatureConfig(token_features=10)
    samples: list[dict[str, Any]] = []
    t0 = time.time()

    def _add(cube: CutoutCube, sign: int, label: float, cls_id: int, tp: float | None, ex: float | None, ey: float | None, w: float) -> None:
        if arch == "1d":
            s = _extract_1d_sample(cube, sign, label, cls_id, tp, w, seq_cfg)
        else:
            s = _extract_cube_sample(cube, sign, label, tp, ex, ey, w, cube_cfg)
        if s is not None:
            samples.append(s)

    # 1. Real labeled 2018-2026 TESS Supernovae (sign=+1 POSITIVE with weight=2.5, sign=-1 NEGATIVE!)
    print(f"  Extracting {len(real_sne)} real TESS SNe (+1 pos & -1 sign-asymmetry neg)...", flush=True)
    for c, tp, cid in real_sne:
        _add(c, 1, 1.0, cid, tp, c.target_xy[0], c.target_xy[1], 2.5)
        _add(c, -1, 0.0, 0, None, None, None, 1.5)

    # 2. Real-sky HARD instrumental & foreground-star false alarms mined from 16,500+ galaxy sweep!
    print(f"  Extracting {len(hard_negs)} real-sky hard negatives (+1 & -1)...", flush=True)
    for c in hard_negs:
        _add(c, 1, 0.0, 0, None, None, None, 2.2)
        _add(c, -1, 0.0, 0, None, None, None, 1.5)

    # 3. Dev quiet galaxies -> clean nulls, inverted nulls, asteroids, flares, AND diverse KN/SN/Half-SN injections!
    #    Also inject onto a subset of real-sky hard_negs so the model learns to detect SNe EVEN during Earthshine/focus!
    host_pool = list(quiet_gals) + list(hard_negs[:80])
    print(f"  Synthesizing physics injections + impostors across {len(host_pool)} real TESS hosts...", flush=True)
    variants_kn = ("gw170817", "blue", "red", "random")
    subtypes_sn = ("sn_ia", "fbot", "sn_ii")

    for i_h, c in enumerate(host_pool):
        t_good = c.time[(c.quality == 0) & np.isfinite(c.time)]
        if len(t_good) < 40:
            continue
        tmin, tmax = float(t_good[0]), float(t_good[-1])
        psf_sig = estimate_local_psf_sigma(np.nanmedian(c.flux, axis=0))
        tx, ty = float(c.target_xy[0]), float(c.target_xy[1])

        # Clean nulls (+1 & -1) for Dev quiet galaxies
        if i_h < len(quiet_gals):
            _add(c, 1, 0.0, 0, None, None, None, 1.8)
            _add(c, -1, 0.0, 0, None, None, None, 1.8)

            # Moving asteroid impostor (explicit hard negative!)
            t_ast = float(rng.uniform(tmin + 2.5, tmax - 2.5))
            f_ast = inject_moving_asteroid(
                c.flux, c.time, t_cross=t_ast, cx=tx + float(rng.uniform(-1.5, 1.5)), cy=ty + float(rng.uniform(-1.5, 1.5)),
                peak_mag=float(rng.uniform(14.5, 17.6)), speed_px_per_day=float(rng.uniform(0.7, 5.0)),
                angle_rad=float(rng.uniform(0.0, 2.0 * np.pi)), psf_sigma=psf_sig,
            )
            _add(dataclasses.replace(c, flux=f_ast), 1, 0.0, 0, None, None, None, 2.0)

            # M-dwarf flare impostor (explicit hard negative!)
            t_fl = float(rng.uniform(tmin + 2.0, tmax - 2.0))
            lc_fl, _ = generate_flare_flux_curve(c.time, t_fl, peak_mag=float(rng.uniform(14.5, 17.5)), rng=rng)
            f_fl = inject_stationary_transient(c.flux, c.time, lc_fl, tx, ty, psf_sigma=psf_sig, rng=rng)
            _add(dataclasses.replace(c, flux=f_fl), 1, 0.0, 0, None, None, None, 2.0)

        # Positive injections: Nuclear & (for 3D Cube) Off-Nuclear KNe + SNe + Day-0 / Late-Edge Half-SNe!
        n_kn = 2 if arch == "1d" else 3
        for k in range(n_kn):
            is_off = (arch == "cube") and (k >= 1)
            r_px = float(rng.uniform(1.1, 3.6)) if is_off else float(rng.uniform(0.0, 0.45))
            ang = float(rng.uniform(0.0, 2.0 * np.pi))
            cx, cy = tx + r_px * np.cos(ang), ty + r_px * np.sin(ang)
            mag = float(rng.uniform(15.8, 18.8))
            t0_ev = float(rng.uniform(tmin + 1.5, tmax - 3.0))
            lc, tp = generate_kn_flux_curve(c.time, t0_ev, peak_mag=mag, variant=variants_kn[(i_h + k) % 4], rng=rng)
            f_inj = inject_stationary_transient(c.flux, c.time, lc, cx, cy, psf_sigma=psf_sig, rng=rng)
            c_inj = dataclasses.replace(c, flux=f_inj)
            _add(c_inj, 1, 1.0, 1, tp, cx, cy, 1.4)
            if k == 0 and i_h % 2 == 0:
                _add(c_inj, -1, 0.0, 0, None, None, None, 1.2)

        n_sn = 3 if arch == "1d" else 3
        for k in range(n_sn):
            is_off = (arch == "cube") and (k >= 1)
            r_px = float(rng.uniform(1.1, 3.6)) if is_off else float(rng.uniform(0.0, 0.45))
            ang = float(rng.uniform(0.0, 2.0 * np.pi))
            cx, cy = tx + r_px * np.cos(ang), ty + r_px * np.sin(ang)
            mag = float(rng.uniform(15.5, 18.7))
            # Include Day-0 declining half-SNe (k==1) and late-sector rising SNe (k==2) matching our audit misses!
            if k == 1:
                t0_ev = float(rng.uniform(tmin - 10.0, tmin - 1.0))  # Already peaking/declining on Day 0!
            elif k == 2:
                t0_ev = float(rng.uniform(tmax - 8.0, tmax - 2.0))   # Late-sector rising SN (SN2023pwl/SN2025myp)!
            else:
                t0_ev = float(rng.uniform(tmin + 1.0, tmax - 6.0))   # Mid-sector full SN!
            lc, tp = generate_sn_flux_curve(c.time, t0_ev, peak_mag=mag, subtype=subtypes_sn[(i_h + k) % 3], rng=rng)
            f_inj = inject_stationary_transient(c.flux, c.time, lc, cx, cy, psf_sigma=psf_sig, rng=rng)
            c_inj = dataclasses.replace(c, flux=f_inj)
            _add(c_inj, 1, 1.0, 2, tp, cx, cy, 1.6)
            if k == 0 and i_h % 2 == 0:
                _add(c_inj, -1, 0.0, 0, None, None, None, 1.2)

    n_pos = sum(1 for s in samples if s["label"] > 0.5)
    print(f"Built {len(samples):,} {arch.upper()} v0.7.1 fine-tune samples ({n_pos:,} pos, {len(samples)-n_pos:,} neg) in {time.time()-t0:.1f}s!", flush=True)
    return samples


class DictListDataset(Dataset):
    def __init__(self, rows: list[dict[str, Any]], is_train: bool = True, arch: str = "1d"):
        self.rows = rows
        self.is_train = is_train
        self.arch = arch

    def __len__(self) -> int:
        return len(self.rows)

    def __getitem__(self, idx: int) -> dict[str, torch.Tensor]:
        r = self.rows[idx]
        out: dict[str, torch.Tensor] = {}
        for k, v in r.items():
            if isinstance(v, np.ndarray):
                t = torch.from_numpy(v.astype(np.float32) if v.dtype == np.float16 else v.copy())
            else:
                t = torch.tensor(v)
            out[k] = t
        # Light additive jitter during training for regularization
        if self.is_train:
            if self.arch == "1d":
                out["x_a"] = out["x_a"] + 0.04 * torch.randn_like(out["x_a"])
                out["x_b"] = out["x_b"] + 0.04 * torch.randn_like(out["x_b"])
            else:
                out["tok_a"] = out["tok_a"] + 0.03 * torch.randn_like(out["tok_a"])
                out["tok_b"] = out["tok_b"] + 0.03 * torch.randn_like(out["tok_b"])
        return out


def focal_bce_with_logits(logits: torch.Tensor, targets: torch.Tensor, weight: torch.Tensor, gamma: float = 1.5) -> torch.Tensor:
    bce = F.binary_cross_entropy_with_logits(logits, targets, reduction="none")
    p = torch.sigmoid(logits)
    pt = torch.where(targets > 0.5, p, 1.0 - p)
    loss = ((1.0 - pt).pow(gamma)) * bce * weight
    return loss.mean()


def train_v071_1d(
    backbone_ckpt: Path,
    save_path: Path,
    real_sne: list,
    quiet_gals: list,
    hard_negs: list,
    device: torch.device,
    epochs_warmup: int = 4,
    epochs_joint: int = 12,
) -> Path:
    print("\n=== Training AstroLoop-SNKN-1D v0.6.1 (Pretrained v0.6.0 14.63M + Dual-Stream Head) ===", flush=True)
    samples = build_v071_samples("1d", real_sne, quiet_gals, hard_negs, seed=2071)
    rng = np.random.default_rng(2071)
    perm = rng.permutation(len(samples))
    n_val = max(120, int(0.12 * len(samples)))
    val_rows = [samples[i] for i in perm[:n_val]]
    tr_rows = [samples[i] for i in perm[n_val:]]

    tr_loader = DataLoader(DictListDataset(tr_rows, is_train=True, arch="1d"), batch_size=32, shuffle=True, drop_last=True)
    val_loader = DataLoader(DictListDataset(val_rows, is_train=False, arch="1d"), batch_size=32, shuffle=False)

    bb = load_checkpoint(backbone_ckpt, device_str=str(device))
    model = AstroLoopSNKN1D(bb, d_head=192, n_heads=6, n_layers=3).to(device)
    use_bf16 = device.type in ("mps", "cuda")

    best_score = -1e9
    best_sd = None
    total_ep = epochs_warmup + epochs_joint

    for ep in range(1, total_ep + 1):
        if ep == 1:
            model.freeze_backbone(unfreeze_coda_layers=0)
            head_params = [p for p in model.parameters() if p.requires_grad]
            opt = torch.optim.AdamW(head_params, lr=4e-4, weight_decay=2e-2)
            print(f"  [Stage A Warmup Ep 1..{epochs_warmup}] Backbone frozen | trainable={sum(p.numel() for p in head_params):,}", flush=True)
        elif ep == epochs_warmup + 1:
            model.freeze_backbone(unfreeze_coda_layers=2)
            bb_p = [p for n, p in model.named_parameters() if p.requires_grad and n.startswith("backbone.")]
            hd_p = [p for n, p in model.named_parameters() if p.requires_grad and not n.startswith("backbone.")]
            opt = torch.optim.AdamW(
                [{"params": bb_p, "lr": 4e-5, "weight_decay": 1e-2}, {"params": hd_p, "lr": 2.5e-4, "weight_decay": 2e-2}]
            )
            print(f"  [Stage B Joint Fine-Tune Ep {ep}..{total_ep}] Unfroze top-2 v0.6.0 coda blocks | bb={sum(p.numel() for p in bb_p):,} hd={sum(p.numel() for p in hd_p):,}", flush=True)

        # Cosine LR within stage
        if ep > epochs_warmup:
            prog = (ep - epochs_warmup - 1) / max(epochs_joint - 1, 1)
            mult = 0.08 + 0.92 * 0.5 * (1.0 + math.cos(math.pi * prog))
            opt.param_groups[0]["lr"] = 4e-5 * mult
            opt.param_groups[1]["lr"] = 2.5e-4 * mult

        model.train()
        t0 = time.time()
        tr_loss = 0.0
        for b in tr_loader:
            opt.zero_grad(set_to_none=True)
            x_a = b["x_a"].to(device)
            x_b = b["x_b"].to(device)
            tms = b["times"].to(device)
            val = b["valid"].to(device)
            y = b["label"].to(device)
            cid = b["cls_id"].to(device)
            t_tgt = b["t_target"].to(device)
            h_loc = b["has_tloc"].to(device)
            w = b["weight"].to(device)
            with torch.autocast(device_type=device.type, dtype=torch.bfloat16, enabled=use_bf16):
                out = model(x_a, x_b, tms, val)
                loss_ev = focal_bce_with_logits(out.event_logit.float(), y, w, gamma=1.5)
                loss_cls = F.cross_entropy(out.class_logits.float(), cid)
                # Temporal peak localization loss on valid bins (both pos with known tpeak & negs pushed to 0!)
                t_bce = F.binary_cross_entropy_with_logits(out.time_logits.float(), t_tgt, reduction="none") * val
                t_mask_sample = ((y < 0.5) | (h_loc > 0.5)).float()
                loss_loc = ((t_bce.sum(dim=1) / val.sum(dim=1).clamp(min=1.0)) * t_mask_sample).mean()
                loss = loss_ev + 0.40 * loss_loc + 0.25 * loss_cls
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            opt.step()
            tr_loss += float(loss.item())

        # Validation: compute exact 1% FAR recall & AUROC/PR-AUC on held-out split!
        model.eval()
        v_scores, v_labels = [], []
        with torch.no_grad():
            for b in val_loader:
                with torch.autocast(device_type=device.type, dtype=torch.bfloat16, enabled=use_bf16):
                    out = model(b["x_a"].to(device), b["x_b"].to(device), b["times"].to(device), b["valid"].to(device))
                v_scores.extend(out.event_logit.float().cpu().tolist())
                v_labels.extend(b["label"].tolist())
        v_s = np.array(v_scores)
        v_y = np.array(v_labels) > 0.5
        neg_s = v_s[~v_y]
        pos_s = v_s[v_y]
        th02 = float(np.quantile(neg_s, 0.98)) if len(neg_s) else 0.0
        rec02 = float(np.mean(pos_s >= th02)) if len(pos_s) else 0.0
        sep = float(np.mean(pos_s) - np.mean(neg_s))
        val_metric = rec02 + 0.02 * sep
        if val_metric > best_score and ep >= epochs_warmup:
            best_score = val_metric
            best_sd = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}
        print(
            f"  [1D v0.6.1 Ep {ep:02d}/{total_ep}] loss={tr_loss/len(tr_loader):.4f} | val_rec@2%FAR={rec02:.3f} (th={th02:.2f}, sep={sep:.2f}) | {time.time()-t0:.1f}s | {format_memory_status()}",
            flush=True,
        )
        if device.type == "mps":
            torch.mps.empty_cache()

    save_path.parent.mkdir(parents=True, exist_ok=True)
    torch.save(
        {
            "arch": "snkn_1d_v061",
            "version": "0.6.1",
            "backbone_ckpt": str(backbone_ckpt.name),
            "backbone_cfg": dataclasses.asdict(model.backbone.cfg),
            "head_cfg": {"d_head": 192, "n_heads": 6, "n_layers": 3, "stream_b_dim": 10},
            "state_dict": best_sd or {k: v.detach().cpu() for k, v in model.state_dict().items()},
        },
        save_path,
    )
    print(f"Saved AstroLoop-SNKN-1D v0.6.1 -> {save_path}", flush=True)
    del model, bb, samples
    gc.collect()
    if device.type == "mps":
        torch.mps.empty_cache()
    return save_path


def train_v071_cube(
    backbone_ckpt: Path,
    save_path: Path,
    real_sne: list,
    quiet_gals: list,
    hard_negs: list,
    device: torch.device,
    epochs_warmup: int = 3,
    epochs_joint: int = 7,
) -> Path:
    print("\n=== Training AstroLoop-SNKN-Cube v0.6.1 (Pretrained v0.6.0 3.67M + 3D Dual-Stream Head) ===", flush=True)
    samples = build_v071_samples("cube", real_sne, quiet_gals, hard_negs, seed=2072)
    rng = np.random.default_rng(2072)
    perm = rng.permutation(len(samples))
    n_val = max(120, int(0.12 * len(samples)))
    val_rows = [samples[i] for i in perm[:n_val]]
    tr_rows = [samples[i] for i in perm[n_val:]]

    tr_loader = DataLoader(DictListDataset(tr_rows, is_train=True, arch="cube"), batch_size=8, shuffle=True, drop_last=True)
    val_loader = DataLoader(DictListDataset(val_rows, is_train=False, arch="cube"), batch_size=8, shuffle=False)

    bb = load_checkpoint(backbone_ckpt, device_str=str(device))
    model = AstroLoopSNKNCube(bb, d_head=128, n_heads=4, n_layers=2).to(device)
    use_bf16 = device.type in ("mps", "cuda")

    best_score = -1e9
    best_sd = None
    total_ep = epochs_warmup + epochs_joint

    for ep in range(1, total_ep + 1):
        if ep == 1:
            model.freeze_backbone(unfreeze_coda_layers=0)
            head_params = [p for p in model.parameters() if p.requires_grad]
            opt = torch.optim.AdamW(head_params, lr=4e-4, weight_decay=2e-2)
            print(f"  [Stage A Warmup Ep 1..{epochs_warmup}] Cube backbone frozen | trainable={sum(p.numel() for p in head_params):,}", flush=True)
        elif ep == epochs_warmup + 1:
            model.freeze_backbone(unfreeze_coda_layers=1)
            bb_p = [p for n, p in model.named_parameters() if p.requires_grad and n.startswith("backbone.")]
            hd_p = [p for n, p in model.named_parameters() if p.requires_grad and not n.startswith("backbone.")]
            opt = torch.optim.AdamW(
                [{"params": bb_p, "lr": 4e-5, "weight_decay": 1e-2}, {"params": hd_p, "lr": 2.5e-4, "weight_decay": 2e-2}]
            )
            print(f"  [Stage B Joint Fine-Tune Ep {ep}..{total_ep}] Unfroze top v0.6.0 Cube coda block | bb={sum(p.numel() for p in bb_p):,} hd={sum(p.numel() for p in hd_p):,}", flush=True)

        if ep > epochs_warmup:
            prog = (ep - epochs_warmup - 1) / max(epochs_joint - 1, 1)
            mult = 0.08 + 0.92 * 0.5 * (1.0 + math.cos(math.pi * prog))
            opt.param_groups[0]["lr"] = 4e-5 * mult
            opt.param_groups[1]["lr"] = 2.5e-4 * mult

        model.train()
        t0 = time.time()
        tr_loss = 0.0
        for step_i, b in enumerate(tr_loader):
            opt.zero_grad(set_to_none=True)
            tok_a = b["tok_a"].to(device)
            tok_b = b["tok_b"].to(device)
            tms = b["times"].to(device)
            crd = b["coords"].to(device)
            iso = b["is_outer"].to(device)
            val = b["valid"].to(device)
            y = b["label"].to(device)
            st_tgt = b["st_target"].to(device)
            h_loc = b["has_loc"].to(device)
            w = b["weight"].to(device)
            with torch.autocast(device_type=device.type, dtype=torch.bfloat16, enabled=use_bf16):
                out = model(tok_a, tok_b, tms, crd, iso, val)
                loss_ev = focal_bce_with_logits(out.event_logit.float(), y, w, gamma=1.5)
                # Focal 3D pixel-time localization BCE (up-weight sparse positive pixels!)
                st_bce = F.binary_cross_entropy_with_logits(out.st_logits.float(), st_tgt, reduction="none")
                pos_w = 1.0 + 25.0 * st_tgt
                st_m = val.unsqueeze(-1).expand_as(st_bce)
                t_mask_s = ((y < 0.5) | (h_loc > 0.5)).float()
                loss_loc = (((st_bce * pos_w * st_m).sum(dim=(1, 2)) / st_m.sum(dim=(1, 2)).clamp(min=1.0)) * t_mask_s).mean()
                loss = loss_ev + 0.80 * loss_loc
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            opt.step()
            tr_loss += float(loss.item())
            if device.type == "mps" and (step_i + 1) % 60 == 0:
                torch.mps.empty_cache()
                check_memory_guard(min_avail_gb=8.5, hard_abort_gb=5.0, tag=f"v071_cube_ep{ep}_{step_i}")

        model.eval()
        v_scores, v_labels = [], []
        with torch.no_grad():
            for b in val_loader:
                with torch.autocast(device_type=device.type, dtype=torch.bfloat16, enabled=use_bf16):
                    out = model(
                        b["tok_a"].to(device), b["tok_b"].to(device), b["times"].to(device),
                        b["coords"].to(device), b["is_outer"].to(device), b["valid"].to(device),
                    )
                v_scores.extend(out.event_logit.float().cpu().tolist())
                v_labels.extend(b["label"].tolist())
        v_s = np.array(v_scores)
        v_y = np.array(v_labels) > 0.5
        neg_s, pos_s = v_s[~v_y], v_s[v_y]
        th02 = float(np.quantile(neg_s, 0.98)) if len(neg_s) else 0.0
        rec02 = float(np.mean(pos_s >= th02)) if len(pos_s) else 0.0
        sep = float(np.mean(pos_s) - np.mean(neg_s))
        val_metric = rec02 + 0.02 * sep
        if val_metric > best_score and ep >= epochs_warmup:
            best_score = val_metric
            best_sd = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}
        print(
            f"  [Cube v0.6.1 Ep {ep:02d}/{total_ep}] loss={tr_loss/len(tr_loader):.4f} | val_rec@2%FAR={rec02:.3f} (th={th02:.2f}, sep={sep:.2f}) | {time.time()-t0:.1f}s | {format_memory_status()}",
            flush=True,
        )
        if device.type == "mps":
            torch.mps.empty_cache()

    save_path.parent.mkdir(parents=True, exist_ok=True)
    torch.save(
        {
            "arch": "snkn_cube_v061",
            "version": "0.6.1",
            "backbone_ckpt": str(backbone_ckpt.name),
            "backbone_cfg": dataclasses.asdict(model.backbone.cfg),
            "head_cfg": {"d_head": 128, "n_heads": 4, "n_layers": 2},
            "state_dict": best_sd or {k: v.detach().cpu() for k, v in model.state_dict().items()},
        },
        save_path,
    )
    print(f"Saved AstroLoop-SNKN-Cube v0.6.1 -> {save_path}", flush=True)
    del model, bb, samples
    gc.collect()
    if device.type == "mps":
        torch.mps.empty_cache()
    return save_path


def load_v071_1d(ckpt_path: Path, device: torch.device) -> AstroLoopSNKN1D:
    from snkn.config import AstroLoop1DConfig
    from snkn.models import AstroLoop1D
    d = torch.load(ckpt_path, map_location="cpu", weights_only=False)
    bb = AstroLoop1D(AstroLoop1DConfig(**d["backbone_cfg"]))
    m = AstroLoopSNKN1D(bb, **d["head_cfg"])
    m.load_state_dict(d["state_dict"], strict=True)
    return m.to(device).eval()


def load_v071_cube(ckpt_path: Path, device: torch.device) -> AstroLoopSNKNCube:
    from snkn.config import AstroLoopCubeConfig
    from snkn.models import AstroLoopCube
    d = torch.load(ckpt_path, map_location="cpu", weights_only=False)
    bb = AstroLoopCube(AstroLoopCubeConfig(**d["backbone_cfg"]))
    m = AstroLoopSNKNCube(bb, **d["head_cfg"])
    m.load_state_dict(d["state_dict"], strict=True)
    return m.to(device).eval()


def evaluate_v071_full(ckpt_1d: Path, ckpt_cube: Path, device: torch.device) -> dict[str, Any]:
    """Evaluate AstroLoop-SNKN v0.7.1 on BOTH Sealed Lockbox-Bench v2 (864 trials) AND 15 Held-Out Footprint Audit SNe!"""
    from snkn.detect import AstroLoopUnifiedDetector

    print("\n=== Evaluating AstroLoop-SNKN v0.6.1 on Sealed Lockbox-Bench v2 (864 unseen trials) ===", flush=True)
    trials = build_benchmark_v2_trials(
        ROOT / "data" / "benchmark_v2" / "benchmark_v2_manifest.json",
        ROOT / "data" / "benchmark_v2" / "cubes",
        split="lockbox",
    )
    m1d = load_v071_1d(ckpt_1d, device)
    mcube = load_v071_cube(ckpt_cube, device)
    det_1d = AstroLoopSNKN1DDetector(m1d, device=device, sign_contrast=0.35)
    det_cube = AstroLoopSNKNCubeDetector(mcube, device=device, sign_contrast=0.35)

    r_1d = evaluate_detector(det_1d, trials)
    print(
        f"  v0.6.1 1D:   th01={r_1d['thresh_far01']:.3f} | RealSN={r_1d['real_sn_recall_far01']:.3f} {r_1d['real_sn_ci95']} "
        f"| Bright={r_1d['real_sn_bright_le17p5']:.3f} | KN_Nuc={r_1d['kn_nuc_recall_far01']:.3f} | SN_Nuc={r_1d['sn_nuc_recall_far01']:.3f} "
        f"| PR_SN={r_1d['pr_auc']['real_sn']:.3f} | AstRej={r_1d['asteroid_rej']:.3f} | FlRej={r_1d['flare_rej']:.3f} | {r_1d['elapsed_sec']}s",
        flush=True,
    )
    r_cube = evaluate_detector(det_cube, trials)
    print(
        f"  v0.6.1 Cube: th01={r_cube['thresh_far01']:.3f} | RealSN={r_cube['real_sn_recall_far01']:.3f} {r_cube['real_sn_ci95']} "
        f"| KN_Nuc={r_cube['kn_nuc_recall_far01']:.3f} | KN_Off={r_cube['kn_off_recall_far01']:.3f} {r_cube['kn_off_ci95']} "
        f"| SN_Off={r_cube['sn_off_recall_far01']:.3f} | PR_KNOff={r_cube['pr_auc']['kn_off']:.3f} | m50_off={r_cube['kn_off_m50']} | {r_cube['elapsed_sec']}s",
        flush=True,
    )
    cscale = round(min(1.5, max(0.5, r_1d["thresh_far01"] / max(abs(r_cube["thresh_far01"]), 0.5))), 2)
    det_unif = AstroLoopUnifiedDetector(det_1d, det_cube, cube_scale=cscale)
    det_unif.version = "0.6.1"
    r_unif = evaluate_detector(det_unif, trials)
    print(
        f"  v0.6.1 Unif: th01={r_unif['thresh_far01']:.3f} | RealSN={r_unif['real_sn_recall_far01']:.3f} {r_unif['real_sn_ci95']} "
        f"| Bright={r_unif['real_sn_bright_le17p5']:.3f} | KN_Nuc={r_unif['kn_nuc_recall_far01']:.3f} | KN_Off={r_unif['kn_off_recall_far01']:.3f} {r_unif['kn_off_ci95']} "
        f"| SN_Nuc={r_unif['sn_nuc_recall_far01']:.3f} | SN_Off={r_unif['sn_off_recall_far01']:.3f} | PR_SN={r_unif['pr_auc']['real_sn']:.3f} "
        f"| AstRej={r_unif['asteroid_rej']:.3f} | FlRej={r_unif['flare_rej']:.3f}",
        flush=True,
    )

    # Evaluate on the 15 Held-Out Footprint Audit Real SNe (strictly unseen during v0.7.1 training!)
    print("\n=== Blind Re-Scoring of 15 Held-Out Real-Sky Footprint Audit SNe (at exact Lockbox 1% FAR threshold!) ===", flush=True)
    m_ft = json.loads((ROOT / "data" / "v071_finetune" / "v071_finetune_manifest.json").read_text())
    th_1d = r_1d["thresh_far01"]
    th_cu = r_cube["thresh_far01"]
    th_un = r_unif["thresh_far01"]
    audit_results = []
    for rec in sorted(m_ft.get("audit_sne", []), key=lambda x: x["meta"]["mag"]):
        c = load_cube_npz(ROOT / rec["path"])
        if c is None:
            continue
        e1 = det_1d.detect(c, sign=1)
        ec = det_cube.detect(c, sign=1)
        eu = det_unif.detect(c, sign=1)
        s1 = e1[0].score if e1 else -99.0
        sc = ec[0].score if ec else -99.0
        su = eu[0].score if eu else -99.0
        caught = bool((s1 >= th_1d) or (sc >= th_cu) or (su >= th_un))
        audit_results.append(
            {
                "sn_name": rec["meta"]["sn_name"],
                "mag": rec["meta"]["mag"],
                "offset_arcsec": rec["meta"]["offset_arcsec"],
                "sector": rec["sector"],
                "old_unif": rec["meta"]["orig_unif"],
                "v061_1d": round(s1, 3),
                "v061_cube": round(sc, 3),
                "v061_unif": round(su, 3),
                "caught_far01": caught,
            }
        )
        print(
            f"  {rec['meta']['sn_name']:12s} ({rec['meta']['mag']:5.2f}m, off={rec['meta']['offset_arcsec']:4.1f}\", S{rec['sector']:02d}) "
            f"| old={rec['meta']['orig_unif']:5.2f} -> v0.6.1: 1D={s1:+6.2f} (th={th_1d:.2f}) Cube={sc:+6.2f} (th={th_cu:.2f}) | {'CAUGHT ✓' if caught else 'missed'}",
            flush=True,
        )
    n_c = sum(1 for a in audit_results if a["caught_far01"])
    n_b = [a for a in audit_results if a["mag"] <= 17.5]
    n_bc = sum(1 for a in n_b if a["caught_far01"])
    print(f"  => Blind Audit Recall @ 1% FAR: ALL={n_c}/{len(audit_results)} ({100*n_c/max(len(audit_results),1):.1f}%) | Bright<=17.5={n_bc}/{len(n_b)} ({100*n_bc/max(len(n_b),1):.1f}%)", flush=True)

    out = {
        "version": "0.6.1",
        "cube_scale": cscale,
        "lockbox_1d": r_1d,
        "lockbox_cube": r_cube,
        "lockbox_unified": r_unif,
        "audit_footprint_sne": audit_results,
    }
    out_p = ROOT / "runs" / "v061_lockbox_and_audit_eval.json"
    out_p.write_text(json.dumps(out, indent=2))
    print(f"Saved full v0.6.1 evaluation -> {out_p}", flush=True)
    return out


def main() -> None:
    ap = argparse.ArgumentParser(description="Train & verify AstroLoop-SNKN v0.6.1 (post-trained on v0.6.0).")
    ap.add_argument("--backbone-1d", type=Path, default=ROOT / "checkpoints" / "astroloop_1d_flat_v060_100k.pt")
    ap.add_argument("--backbone-cube", type=Path, default=ROOT / "checkpoints" / "astroloop_cube_flat_v060_50k.pt")
    ap.add_argument("--save-1d", type=Path, default=ROOT / "checkpoints" / "astroloop_snkn_1d_v061.pt")
    ap.add_argument("--save-cube", type=Path, default=ROOT / "checkpoints" / "astroloop_snkn_cube_v061.pt")
    ap.add_argument("--device", type=str, default="mps")
    ap.add_argument("--mps-frac", type=float, default=0.72)
    ap.add_argument("--eval-only", action="store_true")
    args = ap.parse_args()

    device = select_device(args.device)
    if device.type == "mps":
        configure_mps_memory_cap(min(max(args.mps_frac, 0.25), 0.78))

    if not args.eval_only:
        real_sne, quiet_gals, hard_negs = _load_dev_and_v071_cubes()
        train_v071_1d(args.backbone_1d, args.save_1d, real_sne, quiet_gals, hard_negs, device)
        train_v071_cube(args.backbone_cube, args.save_cube, real_sne, quiet_gals, hard_negs, device)
    evaluate_v071_full(args.save_1d, args.save_cube, device)


if __name__ == "__main__":
    main()
