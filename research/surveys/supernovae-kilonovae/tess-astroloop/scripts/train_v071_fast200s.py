#!/usr/bin/env python3
"""Train & Evaluate AstroLoop v0.7.1 Native 200-Second Fast-Transient Branch (`AstroFast200sNet`).

Directly addresses open reflections `gap_v070_native_200s_fast_branch` and `artifact_post_orbit_gap_settling`:
Trains a compact 4-layer Differential-Attention Transformer (~0.85M params) on native 200s/600s ±12h
zoom cubes (L=256, C=32) to separate:
  0: artifact_gap_glint  (post-orbit 0.22-0.28d downlink thermal settling steps, Earthshine glints,
                          global focus ripples, cosmic-ray spikes, and sign-inverted -1 mirrors)
  1: mdwarf_flare        (Galactic M-dwarf FRED flares: rise 2-15m, FWHM 5-42m, bright static star)
  2: sbo_grb_afterglow   (Extragalactic Shock Breakouts / Orphan GRB Optical Afterglows / FBOTs:
                          smooth rise 15-180m, FWHM 50m-10h, stationary PSF monopole)
  3: slow_sn_kn          (Rising/plateau Supernovae & Kilonovae: >12h timescale)

Runs safely on CPU (~1-2 min on M5 Max, ZERO MPS GPU conflict with live Phase 4 sweeps!) or MPS.
"""

from __future__ import annotations

import argparse
import json
import math
import sys
import time
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.data import DataLoader, TensorDataset

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from snkn.data.cube import CutoutCube
from snkn.data.fast200s import extract_fast200s_tensor
from snkn.models.fast200s_net import AstroFast200sNet, FAST200S_CLASSES
from snkn.physics import make_tess_epsf


def _synth_fast_sample(rng: np.random.Generator, cls_id: int) -> tuple[np.ndarray, np.ndarray, np.ndarray, int, float, np.ndarray] | None:
    """Synthesize a physically realistic native 200s (or 600s) TESS ±12h zoom sample."""
    cad_sec = 200.0 if rng.random() < 0.85 else 600.0
    dt_d = cad_sec / 86400.0
    t_pk = 3205.0
    t_raw = np.arange(3200.5, 3209.5, dt_d)

    # Inject realistic Cycles 5-8 half-orbit (6.85d) 0.20-0.28d downlink gap
    has_gap = rng.random() < (0.85 if cls_id == 0 else 0.35)
    gap_end = None
    if has_gap:
        gap_dur = float(rng.uniform(0.20, 0.28))
        # For artifact class, often place the gap RIGHT before t_pk!
        if cls_id == 0 and rng.random() < 0.65:
            gap_end = t_pk - float(rng.uniform(0.01, 0.12))
        else:
            gap_end = t_pk + float(rng.uniform(-2.5, 2.5))
        keep = (t_raw < gap_end - gap_dur) | (t_raw >= gap_end)
        t_all = t_raw[keep]
    else:
        t_all = t_raw

    T = len(t_all)
    H, W = 17, 17
    bg_sky = float(rng.uniform(80.0, 260.0))
    noise_rms = float(rng.uniform(1.2, 4.5))
    fl = np.full((T, H, W), bg_sky, dtype=np.float32) + rng.normal(0.0, noise_rms, (T, H, W)).astype(np.float32)

    # Static host/star + 6 outer comparison stars
    tx, ty = 8.0, 8.0
    psf_c = make_tess_epsf((H, W), tx, ty, sigma=float(rng.uniform(0.78, 0.96)))
    # M-dwarfs sit on bright static foreground stars; SBOs/GRBs sit on faint/moderate galaxies
    static_amp = float(10 ** rng.uniform(2.3, 4.2)) if cls_id == 1 else float(10 ** rng.uniform(0.5, 3.0))
    fl += (static_amp * psf_c)[None, :, :]

    comp_psfs = []
    for _ in range(6):
        cx = float(rng.choice([2.5, 3.5, 13.5, 14.5])) + float(rng.uniform(-0.5, 0.5))
        cy = float(rng.choice([2.5, 3.5, 13.5, 14.5])) + float(rng.uniform(-0.5, 0.5))
        camp = float(10 ** rng.uniform(2.5, 3.8))
        cp = make_tess_epsf((H, W), cx, cy, sigma=0.85)
        fl += (camp * cp)[None, :, :]
        comp_psfs.append((camp, cp))

    # Common-mode slow focus breathing (always present at subtle level)
    ph = float(rng.uniform(0, 2 * math.pi))
    per = float(rng.uniform(0.8, 3.5))
    breath = float(rng.uniform(0.002, 0.012)) * np.sin(2 * math.pi * (t_all - t_all[0]) / per + ph)
    fl += (breath[:, None, None] * (static_amp * psf_c)[None])
    for camp, cp in comp_psfs:
        fl += (breath[:, None, None] * (camp * cp)[None])

    rise_m, fwhm_m, fade_m = 0.0, 0.0, 0.0
    sbo_lbl = 0.0
    sign_use = 1

    if cls_id == 0:
        # Artifact subtypes: (a) Post-orbit-gap thermal settling step, (b) Earthshine glint, (c) Cosmic ray, (d) Focus surge, (e) Sign-inverted SBO mirror
        sub = int(rng.integers(0, 5))
        if sub == 0 and gap_end is not None:
            # Post-orbit-gap exponential thermal recovery step (correlated with comp stars!)
            dt_g = t_all - gap_end
            tau_d = float(rng.uniform(0.15, 0.65))
            step_amp = float(rng.uniform(15.0, 120.0)) * float(rng.choice([-1.0, 1.0]))
            rec = np.where(dt_g >= 0.0, step_amp * np.exp(-dt_g / tau_d), 0.0).astype(np.float32)
            fl += rec[:, None, None] * psf_c[None]
            for camp, cp in comp_psfs:
                fl += (0.8 * rec[:, None, None] * cp[None])
        elif sub == 1:
            # Sharp Earthshine scattered-light glint across sky + gradient
            w_h = float(rng.uniform(0.8, 5.0))
            glint = float(rng.uniform(40.0, 350.0)) * np.exp(-0.5 * ((t_all - t_pk) / (w_h / 24.0)) ** 2)
            yy, xx = np.mgrid[0:H, 0:W]
            grad = 1.0 + 0.04 * (xx - 8.0) + 0.03 * (yy - 8.0)
            fl += (glint[:, None, None] * grad[None, :, :]).astype(np.float32)
        elif sub == 2:
            # 1-2 frame cosmic ray / strap spike (single pixel!)
            idx0 = int(np.argmin(np.abs(t_all - t_pk)))
            fl[idx0, 8, 8] += float(rng.uniform(40.0, 400.0))
            if rng.random() < 0.35 and idx0 + 1 < T:
                fl[idx0 + 1, 8, 8] += float(rng.uniform(20.0, 150.0))
        elif sub == 3:
            # Global camera thermal focus pulse affecting target AND all comp stars simultaneously
            w_h = float(rng.uniform(1.0, 4.0))
            fp = float(rng.uniform(25.0, 150.0)) * np.exp(-0.5 * ((t_all - t_pk) / (w_h / 24.0)) ** 2)
            fl += (fp[:, None, None] * psf_c[None]).astype(np.float32)
            for camp, cp in comp_psfs:
                fl += (fp[:, None, None] * cp[None]).astype(np.float32)
        else:
            # Sign-inverted (-1) SBO mirror (enforces strict sign equivariance!)
            sign_use = -1
            t0 = t_pk - float(rng.uniform(0.02, 0.08))
            dt_m = (t_all - t0) * 1440.0
            tr = float(rng.uniform(18.0, 90.0))
            tf = float(rng.uniform(60.0, 360.0))
            amp = float(rng.uniform(25.0, 260.0))
            lc = np.where(dt_m >= 0, amp * (1.0 - np.exp(-dt_m / tr)) * np.exp(-dt_m / tf), 0.0)
            fl += (lc[:, None, None] * psf_c[None]).astype(np.float32)

    elif cls_id == 1:
        # Galactic M-dwarf stellar flare (FRED: ultra-fast rise 1-14 min, exponential decay 4-38 min!)
        t0 = t_pk - float(rng.uniform(0.001, 0.008))
        dt_m = (t_all - t0) * 1440.0
        tr = float(rng.uniform(1.0, 10.0))
        tf = float(rng.uniform(4.0, 34.0))
        amp = float(rng.uniform(25.0, 350.0))
        lc = np.where(dt_m >= 0, amp * (1.0 - np.exp(-dt_m / tr)) * np.exp(-dt_m / tf), 0.0)
        fl += (lc[:, None, None] * psf_c[None]).astype(np.float32)
        rise_m, fade_m = tr, tf
        fwhm_m = tr * 0.7 + tf * 0.693

    elif cls_id == 2:
        # Extragalactic Shock Breakout (SBO) / Orphan GRB Optical Afterglow / Ultra-Fast FBOT (FWHM 55m - 10h!)
        sbo_lbl = 1.0
        ox = float(rng.uniform(-1.2, 1.2))
        oy = float(rng.uniform(-1.2, 1.2))
        psf_ev = make_tess_epsf((H, W), tx + ox, ty + oy, sigma=float(rng.uniform(0.78, 0.94)))
        t0 = t_pk - float(rng.uniform(0.015, 0.10))
        dt_m = (t_all - t0) * 1440.0
        if rng.random() < 0.60:
            # Smooth SBO / shock-cooling flash (rise 20-120m, fade 80-480m)
            tr = float(rng.uniform(20.0, 120.0))
            tf = float(rng.uniform(80.0, 480.0))
            amp = float(rng.uniform(18.0, 220.0))
            lc = np.where(dt_m >= 0, amp * (1.0 - np.exp(-dt_m / tr)) * np.exp(-dt_m / tf), 0.0)
            rise_m, fade_m, fwhm_m = tr, tf, tr * 0.8 + tf * 0.7
        else:
            # Orphan GRB optical afterglow (fast rise 10-35m, power-law decay t^-alpha over 1-10h!)
            tr = float(rng.uniform(10.0, 35.0))
            tf = float(rng.uniform(75.0, 360.0))
            alpha = float(rng.uniform(0.9, 1.6))
            amp = float(rng.uniform(22.0, 260.0))
            lc = np.where(dt_m >= 0, amp * (1.0 - np.exp(-dt_m / tr)) * (1.0 + np.maximum(dt_m, 0.0) / tf) ** (-alpha), 0.0)
            rise_m, fade_m, fwhm_m = tr, tf, tr + tf * (2.0 ** (1.0 / alpha) - 1.0)
        fl += (lc[:, None, None] * psf_ev[None]).astype(np.float32)

    else:
        # Slow SN / KN (>12h plateau/rise across the ±12h zoom window)
        t0 = t_pk - float(rng.uniform(0.6, 3.0))
        dt_d_ev = t_all - t0
        tr_d = float(rng.uniform(0.8, 4.0))
        tf_d = float(rng.uniform(2.0, 14.0))
        amp = float(rng.uniform(20.0, 200.0))
        lc = np.where(dt_d_ev >= 0, amp * (1.0 - np.exp(-dt_d_ev / tr_d)) * np.exp(-dt_d_ev / tf_d), 0.0)
        fl += (lc[:, None, None] * psf_c[None]).astype(np.float32)
        rise_m, fade_m, fwhm_m = tr_d * 1440.0, tf_d * 1440.0, (tr_d + tf_d) * 720.0

    cube = CutoutCube("SYN200", t_all, fl, np.ones_like(fl), np.zeros(T, np.int32), (tx, ty), 120.0, -45.0, 95)
    tens = extract_fast200s_tensor(cube, t_pk, tx, ty, n_bins=256, half_window_hours=12.0, sign=sign_use)
    if tens is None:
        return None
    morph = np.array([math.log1p(rise_m), math.log1p(fwhm_m), math.log1p(fade_m)], dtype=np.float32)
    return tens["x"], tens["times"], tens["mask"], cls_id, sbo_lbl, morph


def _build_split(n_per_class: int, seed: int) -> TensorDataset:
    rng = np.random.default_rng(seed)
    xs, ts, ms, ys, sbos, morphs = [], [], [], [], [], []
    for cls_id in range(4):
        got = 0
        while got < n_per_class:
            s = _synth_fast_sample(rng, cls_id)
            if s is None:
                continue
            x, t, m, y, sb, mo = s
            xs.append(x); ts.append(t); ms.append(m); ys.append(y); sbos.append(sb); morphs.append(mo)
            got += 1
    return TensorDataset(
        torch.from_numpy(np.stack(xs)),
        torch.from_numpy(np.stack(ts)),
        torch.from_numpy(np.stack(ms)),
        torch.tensor(ys, dtype=torch.long),
        torch.tensor(sbos, dtype=torch.float32),
        torch.from_numpy(np.stack(morphs)),
    )


def main() -> None:
    ap = argparse.ArgumentParser(description="Train AstroLoop v0.7.1 Native 200s Fast-Transient Neural Branch")
    ap.add_argument("--train-per-class", type=int, default=600)
    ap.add_argument("--val-per-class", type=int, default=150)
    ap.add_argument("--epochs", type=int, default=14)
    ap.add_argument("--batch-size", type=int, default=32)
    ap.add_argument("--lr", type=float, default=1.2e-3)
    ap.add_argument("--device", type=str, default="cpu", help="cpu (safe parallel with MPS sweep) or mps")
    args = ap.parse_args()

    t0 = time.time()
    print(f"=== Building Native 200s Fast-Transient Corpus ({args.train_per_class*4} train / {args.val_per_class*4} val) ===", flush=True)
    tr_ds = _build_split(args.train_per_class, seed=2026071)
    va_ds = _build_split(args.val_per_class, seed=2026999)
    print(f"Dataset ready in {time.time()-t0:.1f}s", flush=True)

    device = torch.device(args.device)
    model = AstroFast200sNet(in_channels=32, d_model=128, n_heads=4, n_layers=4, dropout=0.10).to(device)
    n_params = sum(p.numel() for p in model.parameters())
    print(f"AstroFast200sNet v0.7.1 params={n_params:,} on device={device}", flush=True)

    tr_loader = DataLoader(tr_ds, batch_size=args.batch_size, shuffle=True)
    va_loader = DataLoader(va_ds, batch_size=64, shuffle=False)
    opt = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=2e-2)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=args.epochs, eta_min=5e-5)

    best_score = -1.0
    history = []
    ckpt_path = ROOT / "checkpoints" / "astroloop_fast200s_v071.pt"
    ckpt_path.parent.mkdir(parents=True, exist_ok=True)

    for ep in range(1, args.epochs + 1):
        ep_t0 = time.time()
        model.train()
        tr_loss = 0.0
        n_b = 0
        for x, tm, mk, y, sb, mo in tr_loader:
            x, tm, mk, y, sb, mo = x.to(device), tm.to(device), mk.to(device), y.to(device), sb.to(device), mo.to(device)
            opt.zero_grad(set_to_none=True)
            out = model(x, tm, mk)
            loss_bce = F.binary_cross_entropy_with_logits(out.sbo_event_logit, sb)
            loss_cls = F.cross_entropy(out.class_logits, y)
            # Only supervise morphology on real physical transients (classes 1, 2, 3)
            m_real = (y >= 1).float()
            loss_mo = (F.smooth_l1_loss(out.morph_pred, mo, reduction="none").mean(dim=-1) * m_real).sum() / m_real.sum().clamp(min=1.0)
            loss = 1.5 * loss_bce + 1.0 * loss_cls + 0.25 * loss_mo
            loss.backward()
            nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            opt.step()
            tr_loss += float(loss.item())
            n_b += 1
        sched.step()

        # Validation
        model.eval()
        all_y, all_pred, all_sbo_l, all_sbo_y = [], [], [], []
        with torch.no_grad():
            for x, tm, mk, y, sb, mo in va_loader:
                out = model(x.to(device), tm.to(device), mk.to(device))
                all_y.append(y.numpy())
                all_pred.append(out.class_logits.argmax(dim=-1).cpu().numpy())
                all_sbo_l.append(out.sbo_event_logit.cpu().numpy())
                all_sbo_y.append(sb.numpy())
        y_np = np.concatenate(all_y)
        p_np = np.concatenate(all_pred)
        sl_np = np.concatenate(all_sbo_l)
        sy_np = np.concatenate(all_sbo_y)

        acc4 = float(np.mean(p_np == y_np))
        # SBO/GRB recall at strict 1% FAR on non-SBO (artifacts + M-dwarf flares + slow SNe)!
        neg_scores = sl_np[sy_np < 0.5]
        pos_scores = sl_np[sy_np > 0.5]
        th01 = float(np.quantile(neg_scores, 0.99))
        sbo_rec01 = float(np.mean(pos_scores >= th01))
        flare_rej01 = float(np.mean(sl_np[y_np == 1] < th01))
        art_rej01 = float(np.mean(sl_np[y_np == 0] < th01))

        rec = {
            "epoch": ep,
            "train_loss": round(tr_loss / max(n_b, 1), 4),
            "val_acc4": round(acc4, 4),
            "sbo_recall_far01": round(sbo_rec01, 4),
            "flare_rej_far01": round(flare_rej01, 4),
            "art_gap_rej_far01": round(art_rej01, 4),
            "th01": round(th01, 3),
            "sec": round(time.time() - ep_t0, 1),
        }
        history.append(rec)
        print(
            f"Ep {ep:02d}/{args.epochs} | loss={rec['train_loss']:.4f} | 4-cls={100*acc4:.1f}% "
            f"| SBO/GRB@1%FAR={100*sbo_rec01:.1f}% (th={th01:+.2f}) | FlareRej={100*flare_rej01:.1f}% | Gap/ArtRej={100*art_rej01:.1f}% | {rec['sec']}s",
            flush=True,
        )
        comb = 0.6 * sbo_rec01 + 0.4 * acc4
        if comb > best_score:
            best_score = comb
            torch.save(
                {
                    "version": "0.7.1",
                    "arch": "AstroFast200sNet",
                    "classes": list(FAST200S_CLASSES),
                    "cfg": {"in_channels": 32, "d_model": 128, "n_heads": 4, "n_layers": 4, "logit_cap": 8.0},
                    "state_dict": model.state_dict(),
                    "metrics": rec,
                },
                ckpt_path,
            )

    out_j = ROOT / "runs" / "v071_fast200s_eval.json"
    out_j.write_text(json.dumps({"params": n_params, "best_metrics": max(history, key=lambda r: 0.6 * r["sbo_recall_far01"] + 0.4 * r["val_acc4"]), "history": history}, indent=2))
    print(f"Saved AstroFast200sNet v0.7.1 checkpoint -> {ckpt_path} & report -> {out_j}", flush=True)


if __name__ == "__main__":
    main()
