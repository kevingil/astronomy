#!/usr/bin/env python3
"""Train & Benchmark Stage-1 v7.1 Dual-Stream Learned Full-CCD FCN on CPU (~1 min, ZERO MPS interference!).

Key v7.1 upgrades:
  - 20-channel Dual-Stream (Cleaned 6-SVD Stream A + Un-CPM Stream B) 3x3 ePSF + Raw 1-px maps
  - Zero wrap-around edge corruption (D4 rotations/flips only, no periodic np.roll!)
  - Hard-Negative Top-K Pixel Mining across the entire 11x11 inner tile (suppresses bright variable neighbors!)
  - Reports BOTH center 3x3 target AUROC AND full 11x11 blind-tile max AUROC on Sealed Lockbox!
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
from torch.utils.data import DataLoader, Dataset

warnings.filterwarnings("ignore")
torch.set_num_threads(6)

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from scripts.train_v070_snkn import _load_v070_training_sources
from scripts.train_v073_snkn import inject_cosmic_ray_rts_hot_pixel, load_lockbox_disjoint_harvested_sne
from snkn.benchmark import build_benchmark_v2_trials
from snkn.data.cube import CutoutCube
from snkn.models.stage1_fcn import STAGE1_N_CHANNELS, Stage1FullCCDFCN, extract_stage1_feature_maps
from snkn.physics import estimate_local_psf_sigma, generate_kn_flux_curve, generate_sn_flux_curve, inject_stationary_transient


def _extract_cube_s1(cube: CutoutCube) -> np.ndarray | None:
    good = (cube.quality == 0) & np.isfinite(cube.time)
    if int(np.sum(good)) < 24:
        return None
    t = cube.time[good]
    fl = cube.flux[good].astype(np.float32)
    # Match exact live Full-FFI 120-epoch subsampled cadence!
    if len(t) > 120:
        idx = np.linspace(0, len(t) - 1, 120, dtype=int)
        t = t[idx]
        fl = fl[idx]
    feat, _, _, _, _ = extract_stage1_feature_maps(fl, t)
    return feat


def _make_target_mask(cx: float, cy: float, H: int = 17, W: int = 17) -> np.ndarray:
    yy, xx = np.mgrid[0:H, 0:W].astype(np.float32)
    r2 = (xx - cx) ** 2 + (yy - cy) ** 2
    return np.exp(-0.5 * r2 / (0.85**2)).astype(np.float32)


class Stage1Dataset(Dataset):
    def __init__(self, xs: list[np.ndarray], ys: list[np.ndarray], is_pos: list[bool], augment: bool = True):
        self.xs = xs
        self.ys = ys
        self.is_pos = is_pos
        self.augment = augment

    def __len__(self) -> int:
        return len(self.xs)

    def __getitem__(self, idx: int) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        x = self.xs[idx].copy()
        y = self.ys[idx].copy()
        if self.augment:
            # 8-fold D4 dihedral augmentation (ZERO wrap-around np.roll corruption!)
            k = int(np.random.randint(0, 4))
            if k:
                x = np.rot90(x, k=k, axes=(1, 2)).copy()
                y = np.rot90(y, k=k, axes=(0, 1)).copy()
            if np.random.random() < 0.5:
                x = np.flip(x, axis=2).copy()
                y = np.flip(y, axis=1).copy()
            x = x + 0.015 * np.random.randn(*x.shape).astype(np.float32)
        return torch.from_numpy(x), torch.from_numpy(y), torch.tensor(1.0 if self.is_pos[idx] else 0.0)


def main() -> None:
    t0 = time.time()
    real_sne, quiet_gals, hard_negs = _load_v070_training_sources()
    harv_sne = load_lockbox_disjoint_harvested_sne()
    rng = np.random.default_rng(7101)

    xs, ys, is_pos = [], [], []
    print(f"[Stage-1 v7.1 FCN] Extracting {STAGE1_N_CHANNELS}-ch Dual-Stream maps on {len(real_sne)+len(harv_sne)} real SNe + {len(quiet_gals)} quiet + {len(hard_negs)} hard negs...", flush=True)

    # 1. Real TESS SNe (centered positive targets!)
    for item in real_sne + harv_sne:
        c = item["cube"]
        f = _extract_cube_s1(c)
        if f is not None:
            xs.append(f)
            ys.append(_make_target_mask(c.target_xy[0], c.target_xy[1]))
            is_pos.append(True)

    # 2. Quiet galaxies + Synthetic KN/SN injections + Synthetic 1-px Cosmic-Ray RTS hot pixels!
    for c in quiet_gals:
        f_q = _extract_cube_s1(c)
        if f_q is not None:
            xs.append(f_q); ys.append(np.zeros((17, 17), dtype=np.float32)); is_pos.append(False)
        for _ in range(2):
            c_rts = inject_cosmic_ray_rts_hot_pixel(c, rng)
            f_rts = _extract_cube_s1(c_rts)
            if f_rts is not None:
                xs.append(f_rts); ys.append(np.zeros((17, 17), dtype=np.float32)); is_pos.append(False)
        t_g = c.time[(c.quality == 0) & np.isfinite(c.time)]
        if len(t_g) >= 35:
            tmin, tmax = float(t_g[0]), float(t_g[-1])
            psf_s = estimate_local_psf_sigma(np.nanmedian(c.flux, axis=0))
            for kind in ("kn", "sn", "sn_faint"):
                cx = float(rng.uniform(4.5, 12.5))
                cy = float(rng.uniform(4.5, 12.5))
                mag = float(rng.uniform(15.5, 18.2)) if kind != "sn_faint" else float(rng.uniform(17.2, 18.8))
                if kind == "kn":
                    lc, _ = generate_kn_flux_curve(c.time, float(rng.uniform(tmin + 1.5, tmax - 3.0)), peak_mag=mag, variant="gw170817", rng=rng)
                else:
                    lc, _ = generate_sn_flux_curve(c.time, float(rng.uniform(tmin - 6.0, tmax - 4.0)), peak_mag=mag, subtype="sn_ia", rng=rng)
                c_inj = dataclasses.replace(c, flux=inject_stationary_transient(c.flux, c.time, lc, cx, cy, psf_sigma=psf_s, rng=rng))
                f_i = _extract_cube_s1(c_inj)
                if f_i is not None:
                    xs.append(f_i); ys.append(_make_target_mask(cx, cy)); is_pos.append(True)

    # 3. Real-sky hard negatives (variables, focus ripples, dipoles, Earthshine, straps)
    for c, _ in hard_negs:
        f_h = _extract_cube_s1(c)
        if f_h is not None:
            xs.append(f_h); ys.append(np.zeros((17, 17), dtype=np.float32)); is_pos.append(False)

    print(f"Built {len(xs)} Stage-1 v7.1 Dual-Stream maps ({sum(is_pos)} pos, {len(xs)-sum(is_pos)} neg) in {time.time()-t0:.1f}s!", flush=True)

    perm = rng.permutation(len(xs))
    n_val = max(120, int(0.12 * len(xs)))
    va_idx, tr_idx = perm[:n_val], perm[n_val:]
    tr_dl = DataLoader(Stage1Dataset([xs[i] for i in tr_idx], [ys[i] for i in tr_idx], [is_pos[i] for i in tr_idx], augment=True), batch_size=32, shuffle=True)
    va_dl = DataLoader(Stage1Dataset([xs[i] for i in va_idx], [ys[i] for i in va_idx], [is_pos[i] for i in va_idx], augment=False), batch_size=32, shuffle=False)

    model = Stage1FullCCDFCN(in_ch=STAGE1_N_CHANNELS, hidden=48)
    n_p = sum(p.numel() for p in model.parameters())
    print(f"Training Stage1FullCCDFCN v7.1 ({n_p:,} params) on CPU for 22 epochs...", flush=True)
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
            # 1. Pixel-level focal BCE on positive target PSF + all background pixels
            bce = F.binary_cross_entropy_with_logits(logits, by, reduction="none")
            pt = torch.exp(-bce.clamp(max=15.0))
            pw = 1.0 + 22.0 * by
            loss_pix = ((1.0 - pt).pow(1.5) * bce * pw * inner_m).sum() / inner_m.sum().clamp(min=1.0) / bx.shape[0]
            # 2. Hard-Negative Top-4 Pixel Mining on background pixels (by < 0.05) -> crushes bright variable neighbors!
            bg_mask = (by < 0.05) & (inner_m > 0.5)
            bg_logits = logits.masked_fill(~bg_mask, -30.0).reshape(bx.shape[0], -1)
            top4_bg = bg_logits.topk(k=4, dim=1).values
            loss_hnm = F.binary_cross_entropy_with_logits(top4_bg, torch.zeros_like(top4_bg))
            # 3. Positive peak logit loss (on true target peak for pos, max inner for neg)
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
    ckpt_p = ROOT / "checkpoints" / "stage1_fcn_v71.pt"
    torch.save({"version": "7.1", "in_ch": STAGE1_N_CHANNELS, "hidden": 48, "state_dict": best_sd, "val_auroc": round(best_auroc, 4)}, ckpt_p)
    print(f"Saved Stage-1 v7.1 FCN -> {ckpt_p} (val AUROC={best_auroc:.4f})", flush=True)

    # Strict Sealed Lockbox Benchmark (BOTH target 3x3 AND blind full 11x11 tile max!)
    bench_dir = ROOT / "data" / "benchmark_v2"
    trials = build_benchmark_v2_trials(bench_dir / "benchmark_v2_manifest.json", bench_dir / "cubes", split="lockbox")
    model.eval()
    sc_tile: dict[str, list[float]] = {"real_sn": [], "inj_kn_nuc": [], "inj_kn_off": [], "neg_clean": [], "neg_rts": []}
    sc_tgt: dict[str, list[float]] = {"real_sn": [], "inj_kn_nuc": [], "inj_kn_off": [], "neg_clean": [], "neg_rts": []}
    with torch.no_grad():
        for tr in trials:
            if tr.category not in ("real_sn", "inj_kn_nuc", "inj_kn_off", "neg_clean"):
                continue
            f = _extract_cube_s1(tr.cube)
            if f is None:
                continue
            lg = model(torch.from_numpy(f[None]))[0].numpy()
            sc_tile[tr.category].append(float(lg[3:14, 3:14].max()))
            tx, ty = int(round(tr.cube.target_xy[0])), int(round(tr.cube.target_xy[1]))
            sc_tgt[tr.category].append(float(lg[max(0, ty - 2) : ty + 3, max(0, tx - 2) : tx + 3].max()))
            if tr.category == "neg_clean":
                c_rts = inject_cosmic_ray_rts_hot_pixel(tr.cube, rng)
                f_r = _extract_cube_s1(c_rts)
                if f_r is not None:
                    lgr = model(torch.from_numpy(f_r[None]))[0].numpy()
                    sc_tile["neg_rts"].append(float(lgr[3:14, 3:14].max()))
                    sc_tgt["neg_rts"].append(float(lgr[6:11, 6:11].max()))

    for lbl, sd in [("BLIND 11x11 TILE MAX", sc_tile), ("TARGET 5x5 LOCAL MAX", sc_tgt)]:
        na = np.array(sd["neg_clean"])
        th05 = float(np.quantile(na, 0.95))
        th02 = float(np.quantile(na, 0.98))
        print(f"\n=== Stage-1 v7.1 FCN Sealed Lockbox [{lbl}] (th@5%={th05:+.2f}, th@2%={th02:+.2f}) ===", flush=True)
        for k in ("real_sn", "inj_kn_nuc", "inj_kn_off", "neg_rts"):
            arr = np.array(sd[k])
            au = float(np.mean(arr[:, None] > na[None, :]) + 0.5 * np.mean(arr[:, None] == na[None, :]))
            print(f"  {k:12s} (N={len(arr):3d}): AUROC={au:.4f} | @5%FAR={100*np.mean(arr>=th05):5.1f}% | @2%FAR={100*np.mean(arr>=th02):5.1f}%", flush=True)

    # Full 2048x2048 CCD inference speed benchmark (64 subtiles of 280x280 on CPU!)
    t_sp = time.time()
    with torch.no_grad():
        dummy = torch.randn(4, STAGE1_N_CHANNELS, 280, 280)
        for _ in range(16):
            _ = model(dummy)
    print(f"\n  Full 2048x2048 CCD FCN inference speed (64 subtiles on CPU): {time.time()-t_sp:.2f}s!", flush=True)


if __name__ == "__main__":
    main()
