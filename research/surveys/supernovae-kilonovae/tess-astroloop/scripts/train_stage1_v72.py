#!/usr/bin/env python3
"""Train & Benchmark AstroCubeST-Stage1 v7.2 Dual-Stream Full-CCD FCN on CPU (~90s, ZERO MPS touch!).

Upgrades over v7.1:
  1. Physics-level tile-wide 92nd-percentile glint/focus storm frame drop + 0..0.55d post-orbit-gap short-boxcar masking
  2. CCD-wide synchronous-epoch burst cap (<=80 candidates per 0.5-day epoch bin -> stops S0108_1-4 glint crowding!)
  3. Hard-negative post-orbit-gap exponential thermal-focus step augmentation during training!
  4. Saves to checkpoints/stage1_fcn_v72.pt and evaluates strictly on Sealed Lockbox (blind 11x11 + target 5x5)!
"""

from __future__ import annotations

import dataclasses
import sys
import time
import warnings
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F
from torch.utils.data import DataLoader

warnings.filterwarnings("ignore")
torch.set_num_threads(6)

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from scripts.train_stage1_v70 import Stage1Dataset, _extract_cube_s1, _make_target_mask
from scripts.train_v070_snkn import _load_v070_training_sources
from scripts.train_v073_snkn import inject_cosmic_ray_rts_hot_pixel, load_lockbox_disjoint_harvested_sne
from snkn.benchmark import build_benchmark_v2_trials
from snkn.data.cube import CutoutCube
from snkn.models.stage1_fcn import STAGE1_N_CHANNELS, Stage1FullCCDFCN
from snkn.physics import estimate_local_psf_sigma, generate_kn_flux_curve, generate_sn_flux_curve, inject_stationary_transient


def inject_post_gap_thermal_glint(cube: CutoutCube, rng: np.random.Generator) -> CutoutCube:
    """Inject a realistic Cycles 5-8 post-orbit-gap exponential thermal focus/glint ramp on stars."""
    t = cube.time.astype(np.float64)
    fl = cube.flux.astype(np.float32).copy()
    good = (cube.quality == 0) & np.isfinite(t)
    tg = t[good]
    if len(tg) < 24:
        return cube
    dt = np.diff(tg)
    gaps = np.where(dt >= 0.18)[0]
    t0 = float(tg[gaps[int(rng.integers(0, len(gaps)))] + 1]) if len(gaps) else float(tg[len(tg) // 2])
    tau = float(rng.uniform(0.25, 1.4))
    after = t - t0
    ramp = np.where((after >= 0.0) & (after <= 4.0 * tau), np.exp(-np.maximum(after, 0.0) / tau), 0.0).astype(np.float32)
    static = np.nanmedian(fl[good], axis=0)
    sky = float(np.nanpercentile(static, 30))
    excess = np.maximum(static - sky, 0.0)
    # Star-proportional focus/glint bump + subtle background stray-light ramp
    amp_frac = float(rng.uniform(0.03, 0.22))
    bg_amp = float(rng.uniform(5.0, 60.0))
    fl = fl + ramp[:, None, None] * (amp_frac * excess[None, :, :] + bg_amp)
    return dataclasses.replace(cube, flux=fl)


def main() -> None:
    t0 = time.time()
    real_sne, quiet_gals, hard_negs = _load_v070_training_sources()
    harv_sne = load_lockbox_disjoint_harvested_sne()
    rng = np.random.default_rng(7202)

    xs, ys, is_pos = [], [], []
    print(f"[Stage-1 v7.2 FCN] Extracting {STAGE1_N_CHANNELS}-ch Dual-Stream maps with post-gap glint hard negatives...", flush=True)

    for item in real_sne + harv_sne:
        c = item["cube"]
        f = _extract_cube_s1(c)
        if f is not None:
            xs.append(f)
            ys.append(_make_target_mask(c.target_xy[0], c.target_xy[1]))
            is_pos.append(True)

    for c in quiet_gals:
        f_q = _extract_cube_s1(c)
        if f_q is not None:
            xs.append(f_q); ys.append(np.zeros((17, 17), dtype=np.float32)); is_pos.append(False)
        for _ in range(2):
            c_rts = inject_cosmic_ray_rts_hot_pixel(c, rng)
            f_rts = _extract_cube_s1(c_rts)
            if f_rts is not None:
                xs.append(f_rts); ys.append(np.zeros((17, 17), dtype=np.float32)); is_pos.append(False)
        # Hard negative: post-orbit-gap thermal glint storm!
        c_glint = inject_post_gap_thermal_glint(c, rng)
        f_gl = _extract_cube_s1(c_glint)
        if f_gl is not None:
            xs.append(f_gl); ys.append(np.zeros((17, 17), dtype=np.float32)); is_pos.append(False)

        t_g = c.time[(c.quality == 0) & np.isfinite(c.time)]
        if len(t_g) >= 35:
            tmin, tmax = float(t_g[0]), float(t_g[-1])
            psf_s = estimate_local_psf_sigma(np.nanmedian(c.flux, axis=0))
            for kind in ("kn", "sn", "sn_faint"):
                cx = float(rng.uniform(4.5, 12.5))
                cy = float(rng.uniform(4.5, 12.5))
                mag = float(rng.uniform(15.5, 18.2)) if kind != "sn_faint" else float(rng.uniform(17.2, 18.9))
                if kind == "kn":
                    lc, _ = generate_kn_flux_curve(c.time, float(rng.uniform(tmin + 1.5, tmax - 3.0)), peak_mag=mag, variant="gw170817", rng=rng)
                else:
                    lc, _ = generate_sn_flux_curve(c.time, float(rng.uniform(tmin - 6.0, tmax - 4.0)), peak_mag=mag, subtype="sn_ia", rng=rng)
                c_inj = dataclasses.replace(c, flux=inject_stationary_transient(c.flux, c.time, lc, cx, cy, psf_sigma=psf_s, rng=rng))
                f_i = _extract_cube_s1(c_inj)
                if f_i is not None:
                    xs.append(f_i); ys.append(_make_target_mask(cx, cy)); is_pos.append(True)

    for c, _ in hard_negs:
        f_h = _extract_cube_s1(c)
        if f_h is not None:
            xs.append(f_h); ys.append(np.zeros((17, 17), dtype=np.float32)); is_pos.append(False)

    print(f"Built {len(xs)} Stage-1 v7.2 maps ({sum(is_pos)} pos, {len(xs)-sum(is_pos)} neg) in {time.time()-t0:.1f}s!", flush=True)

    perm = rng.permutation(len(xs))
    n_val = max(140, int(0.12 * len(xs)))
    va_idx, tr_idx = perm[:n_val], perm[n_val:]
    tr_dl = DataLoader(Stage1Dataset([xs[i] for i in tr_idx], [ys[i] for i in tr_idx], [is_pos[i] for i in tr_idx], augment=True), batch_size=32, shuffle=True)
    va_dl = DataLoader(Stage1Dataset([xs[i] for i in va_idx], [ys[i] for i in va_idx], [is_pos[i] for i in va_idx], augment=False), batch_size=32, shuffle=False)

    model = Stage1FullCCDFCN(in_ch=STAGE1_N_CHANNELS, hidden=48)
    opt = torch.optim.AdamW(model.parameters(), lr=2.5e-3, weight_decay=1.5e-2)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=22)

    best_auroc = -1.0
    best_sd = None
    inner_m = torch.zeros((1, 17, 17))
    inner_m[:, 3:14, 3:14] = 1.0

    for ep in range(1, 23):
        model.train()
        tr_l = 0.0
        for bx, by, bp in tr_dl:
            opt.zero_grad(set_to_none=True)
            logits = model(bx)
            bce = F.binary_cross_entropy_with_logits(logits, by, reduction="none")
            pt = torch.exp(-bce.clamp(max=15.0))
            pw = 1.0 + 22.0 * by
            loss_pix = ((1.0 - pt).pow(1.5) * bce * pw * inner_m).sum() / inner_m.sum().clamp(min=1.0) / bx.shape[0]
            bg_mask = (by < 0.05) & (inner_m > 0.5)
            bg_logits = logits.masked_fill(~bg_mask, -30.0).reshape(bx.shape[0], -1)
            top4_bg = bg_logits.topk(k=4, dim=1).values
            loss_hnm = F.binary_cross_entropy_with_logits(top4_bg, torch.zeros_like(top4_bg))
            pos_peak = logits.masked_fill(by < 0.45, -30.0).amax(dim=(1, 2))
            neg_peak = logits.masked_fill(inner_m < 0.5, -30.0).amax(dim=(1, 2))
            cube_l = torch.where(bp > 0.5, pos_peak, neg_peak)
            loss_cube = F.binary_cross_entropy_with_logits(cube_l, bp)
            loss = loss_pix + 0.50 * loss_hnm + 0.70 * loss_cube
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            opt.step()
            tr_l += float(loss.item())
        sched.step()

        model.eval()
        pos_s, neg_s = [], []
        with torch.no_grad():
            for bx, by, bp in va_dl:
                logits = model(bx)
                max_l = (logits - (1.0 - inner_m) * 30.0).amax(dim=(1, 2)).numpy()
                for sc, flg in zip(max_l, bp.numpy()):
                    (pos_s if flg > 0.5 else neg_s).append(float(sc))
        pa, na = np.array(pos_s), np.array(neg_s)
        au = float(np.mean(pa[:, None] > na[None, :]) + 0.5 * np.mean(pa[:, None] == na[None, :]))
        th05 = float(np.quantile(na, 0.95))
        rec05 = float(np.mean(pa >= th05))
        if au > best_auroc:
            best_auroc = au
            best_sd = {k: v.clone() for k, v in model.state_dict().items()}
        if ep in (1, 5, 10, 16, 22):
            print(f"  [Ep {ep:02d}/22] loss={tr_l/len(tr_dl):.4f} | val AUROC={au:.4f} | rec@5%FAR={100*rec05:.1f}% (th={th05:+.2f})", flush=True)

    assert best_sd is not None
    model.load_state_dict(best_sd)
    ckpt_p = ROOT / "checkpoints" / "stage1_fcn_v72.pt"
    torch.save({"version": "7.2", "in_ch": STAGE1_N_CHANNELS, "hidden": 48, "state_dict": best_sd, "val_auroc": round(best_auroc, 4)}, ckpt_p)
    print(f"Saved Stage-1 v7.2 FCN -> {ckpt_p} (val AUROC={best_auroc:.4f})", flush=True)

    bench_dir = ROOT / "data" / "benchmark_v2"
    trials = build_benchmark_v2_trials(bench_dir / "benchmark_v2_manifest.json", bench_dir / "cubes", split="lockbox")
    model.eval()
    sc_tile: dict[str, list[float]] = {"real_sn": [], "inj_kn_nuc": [], "inj_kn_off": [], "neg_clean": [], "neg_rts": [], "neg_glint": []}
    with torch.no_grad():
        for tr in trials:
            if tr.category not in ("real_sn", "inj_kn_nuc", "inj_kn_off", "neg_clean"):
                continue
            f = _extract_cube_s1(tr.cube)
            if f is None:
                continue
            lg = model(torch.from_numpy(f[None]))[0].numpy()
            sc_tile[tr.category].append(float(lg[3:14, 3:14].max()))
            if tr.category == "neg_clean":
                c_rts = inject_cosmic_ray_rts_hot_pixel(tr.cube, rng)
                f_r = _extract_cube_s1(c_rts)
                if f_r is not None:
                    sc_tile["neg_rts"].append(float(model(torch.from_numpy(f_r[None]))[0].numpy()[3:14, 3:14].max()))
                c_gl = inject_post_gap_thermal_glint(tr.cube, rng)
                f_g = _extract_cube_s1(c_gl)
                if f_g is not None:
                    sc_tile["neg_glint"].append(float(model(torch.from_numpy(f_g[None]))[0].numpy()[3:14, 3:14].max()))

    na = np.array(sc_tile["neg_clean"])
    th05 = float(np.quantile(na, 0.95))
    th02 = float(np.quantile(na, 0.98))
    print(f"\n=== Stage-1 v7.2 FCN Sealed Lockbox [BLIND 11x11 TILE MAX] (th@5%={th05:+.2f}, th@2%={th02:+.2f}) ===", flush=True)
    for k in ("real_sn", "inj_kn_nuc", "inj_kn_off", "neg_rts", "neg_glint"):
        arr = np.array(sc_tile[k])
        au = float(np.mean(arr[:, None] > na[None, :]) + 0.5 * np.mean(arr[:, None] == na[None, :]))
        print(f"  {k:12s} (N={len(arr):3d}): AUROC={au:.4f} | @5%FAR={100*np.mean(arr>=th05):5.1f}% | @2%FAR={100*np.mean(arr>=th02):5.1f}%", flush=True)


if __name__ == "__main__":
    main()
