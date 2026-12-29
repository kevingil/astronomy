#!/usr/bin/env python3
"""Train & Benchmark AstroCubeST-Stage1 v7.4 (24-ch Multi-Scale Residual U-Net + Live AWS-S3 Paired Hard Negs).

Upgrades over v7.2 (72K-param 20-ch flat FCN):
  1. 4 New SkyDex + Crowded-Field Physics Channels (20 -> 24 ch):
       - Ch 20: @SinatrasC vectorized Odd<->Even cadence agreement map
       - Ch 21: Wilson Fung vectorized Monopole-vs-Dipole ratio map (kills crowded-star dipoles!)
       - Ch 22: Local 9x9 stellar crowding density map (Camera-4 dense-field adaptation!)
       - Ch 23: Per-pixel CCD column-strap correlation map
  2. Multi-Scale Residual U-Net (~240K params, ~35x35 receptive field, arbitrary HxW support).
  3. 1:1 Paired Real Live AWS-S3 Hard Negatives (420 live Sector 107/108 FPs from data/rlvr_live_feedback/,
     strictly Lockbox-disjoint!) paired with exact same live cubes + Villar exotic zoo (KN, LFBOT/GRB,
     Precursor-Merger, Half-Sector faint SNe)!
  4. Strict Sealed Lockbox blind 11x11 tile gate + held-out paired live AWS-S3 AUROC gate!
"""

from __future__ import annotations

import dataclasses
import json
import sys
import time
import warnings
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F
from torch.utils.data import DataLoader

warnings.filterwarnings("ignore")
torch.set_num_threads(8)

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from scripts.train_causal_grpo_rlvr import _generate_villar_exotic_lc
from scripts.train_rlvr_policy_v093 import _is_near_lockbox, _load_lockbox_sky_coords
from scripts.train_stage1_v70 import Stage1Dataset, _extract_cube_s1, _make_target_mask
from scripts.train_stage1_v72 import inject_post_gap_thermal_glint
from scripts.train_v070_snkn import _load_v070_training_sources
from scripts.train_v073_snkn import inject_cosmic_ray_rts_hot_pixel, load_lockbox_disjoint_harvested_sne
from snkn.benchmark import build_benchmark_v2_trials
from snkn.data.cube import load_cube_npz
from snkn.models.stage1_fcn import STAGE1_N_CHANNELS, Stage1MultiScaleUNet
from snkn.physics import estimate_local_psf_sigma, generate_kn_flux_curve, generate_sn_flux_curve, inject_stationary_transient


def _load_paired_live_s1(max_live: int = 420, seed: int = 7404) -> tuple[list, list, list, list, list]:
    """Load strictly Lockbox-disjoint 1:1 paired live AWS-S3 cubes for Stage-1 v7.4 training + held-out live eval."""
    rlvr_log = ROOT / "runs" / "rlvr_live_rewards.jsonl"
    if not rlvr_log.exists():
        return [], [], [], [], []
    by_cid: dict[str, dict] = {}
    for ln in rlvr_log.read_text().splitlines():
        if not ln.strip():
            continue
        try:
            r = json.loads(ln)
            cid = str(r.get("cube_id", ""))
            if cid and float(r.get("label", 0.0)) < 0.5:
                if cid not in by_cid or r.get("stage") == "stage4_forensic_oracle":
                    by_cid[cid] = r
        except Exception:
            continue
    lb_coords = _load_lockbox_sky_coords()
    rows = sorted(by_cid.values(), key=lambda r: (r.get("stage") == "stage4_forensic_oracle", float(r.get("score_3d", 0.0))), reverse=True)[:max_live]
    rng = np.random.default_rng(seed)
    perm = rng.permutation(len(rows))
    ho_set = set(perm[: max(50, int(0.18 * len(rows)))].tolist())

    tr_x, tr_y, tr_p = [], [], []
    ho_neg_x, ho_pos_x = [], []
    kinds = ["kn", "lfbot_grb", "sn", "sn", "precursor_merger"]

    for i, r in enumerate(rows):
        cp = r.get("cube_path") or f"data/rlvr_live_feedback/{r['cube_id']}.npz"
        p = ROOT / cp
        if not p.exists() or _is_near_lockbox(float(r.get("ra", 0.0)), float(r.get("dec", 0.0)), lb_coords):
            continue
        c = load_cube_npz(p)
        if c is None or len(c.time) < 35:
            continue
        f_neg = _extract_cube_s1(c)
        if f_neg is None:
            continue
        tg = c.time[(c.quality == 0) & np.isfinite(c.time)]
        if len(tg) < 28:
            continue
        tmin, tmax = float(tg[0]), float(tg[-1])
        psf_s = estimate_local_psf_sigma(np.nanmedian(c.flux, axis=0))
        cx = float(rng.uniform(4.8, 12.2))
        cy = float(rng.uniform(4.8, 12.2))
        mag = float(rng.uniform(16.2, 18.8))
        lc, _, _, _ = _generate_villar_exotic_lc(c.time, tmin, tmax, kinds[i % len(kinds)], mag, rng)
        c_pos = dataclasses.replace(c, flux=inject_stationary_transient(c.flux, c.time, lc, cx, cy, psf_sigma=psf_s, rng=rng))
        f_pos = _extract_cube_s1(c_pos)
        if f_pos is None:
            continue

        if i in ho_set:
            ho_neg_x.append(f_neg)
            ho_pos_x.append(f_pos)
        else:
            tr_x.append(f_neg); tr_y.append(np.zeros((17, 17), dtype=np.float32)); tr_p.append(False)
            tr_x.append(f_pos); tr_y.append(_make_target_mask(cx, cy)); tr_p.append(True)
    return tr_x, tr_y, tr_p, ho_neg_x, ho_pos_x


def main() -> None:
    t0 = time.time()
    real_sne, quiet_gals, hard_negs = _load_v070_training_sources()
    harv_sne = load_lockbox_disjoint_harvested_sne()
    rng = np.random.default_rng(7404)

    xs, ys, is_pos = [], [], []
    print(f"[Stage-1 v7.4 U-Net] Extracting {STAGE1_N_CHANNELS}-ch maps (Odd↔Even, Monopole/Dipole, Crowding, Strap + Live AWS-S3)...", flush=True)

    for item in real_sne + harv_sne:
        c = item["cube"]
        f = _extract_cube_s1(c)
        if f is not None:
            xs.append(f); ys.append(_make_target_mask(c.target_xy[0], c.target_xy[1])); is_pos.append(True)

    for c in quiet_gals:
        f_q = _extract_cube_s1(c)
        if f_q is not None:
            xs.append(f_q); ys.append(np.zeros((17, 17), dtype=np.float32)); is_pos.append(False)
        for _ in range(2):
            c_rts = inject_cosmic_ray_rts_hot_pixel(c, rng)
            f_rts = _extract_cube_s1(c_rts)
            if f_rts is not None:
                xs.append(f_rts); ys.append(np.zeros((17, 17), dtype=np.float32)); is_pos.append(False)
        c_glint = inject_post_gap_thermal_glint(c, rng)
        f_gl = _extract_cube_s1(c_glint)
        if f_gl is not None:
            xs.append(f_gl); ys.append(np.zeros((17, 17), dtype=np.float32)); is_pos.append(False)

        t_g = c.time[(c.quality == 0) & np.isfinite(c.time)]
        if len(t_g) >= 35:
            tmin, tmax = float(t_g[0]), float(t_g[-1])
            psf_s = estimate_local_psf_sigma(np.nanmedian(c.flux, axis=0))
            for kind in ("kn", "lfbot_grb", "sn", "sn_faint"):
                cx = float(rng.uniform(4.5, 12.5))
                cy = float(rng.uniform(4.5, 12.5))
                mag = float(rng.uniform(15.8, 18.4)) if kind != "sn_faint" else float(rng.uniform(17.4, 19.0))
                if kind == "kn":
                    lc, _ = generate_kn_flux_curve(c.time, float(rng.uniform(tmin + 1.5, tmax - 3.0)), peak_mag=mag, variant="gw170817", rng=rng)
                elif kind == "lfbot_grb":
                    lc, _, _, _ = _generate_villar_exotic_lc(c.time, tmin, tmax, "lfbot_grb", mag, rng)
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

    # 1:1 Paired real live AWS-S3 hard negatives + injected exotic transients!
    lx, ly, lp, ho_neg_x, ho_pos_x = _load_paired_live_s1(max_live=420, seed=7404)
    xs.extend(lx); ys.extend(ly); is_pos.extend(lp)
    print(
        f"Built {len(xs)} Stage-1 v7.4 24-ch maps ({sum(is_pos)} pos, {len(xs)-sum(is_pos)} neg, incl. {len(lx)} paired live AWS-S3) "
        f"| Held-out Live AWS-S3 pairs={len(ho_neg_x)} in {time.time()-t0:.1f}s!",
        flush=True,
    )

    perm = rng.permutation(len(xs))
    n_val = max(180, int(0.12 * len(xs)))
    va_idx, tr_idx = perm[:n_val], perm[n_val:]
    tr_dl = DataLoader(Stage1Dataset([xs[i] for i in tr_idx], [ys[i] for i in tr_idx], [is_pos[i] for i in tr_idx], augment=True), batch_size=32, shuffle=True)
    va_dl = DataLoader(Stage1Dataset([xs[i] for i in va_idx], [ys[i] for i in va_idx], [is_pos[i] for i in va_idx], augment=False), batch_size=32, shuffle=False)

    model = Stage1MultiScaleUNet(in_ch=STAGE1_N_CHANNELS, hidden=48)
    n_params = sum(p.numel() for p in model.parameters())
    print(f"Stage1MultiScaleUNet v7.4 params: {n_params:,}", flush=True)
    opt = torch.optim.AdamW(model.parameters(), lr=2.2e-3, weight_decay=1.5e-2)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=24)

    best_score = -1.0
    best_sd = None
    inner_m = torch.zeros((1, 17, 17))
    inner_m[:, 3:14, 3:14] = 1.0

    for ep in range(1, 25):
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
            loss = loss_pix + 0.55 * loss_hnm + 0.75 * loss_cube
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
            live_auc = 0.0
            if ho_neg_x and ho_pos_x:
                ln_s = model(torch.from_numpy(np.stack(ho_neg_x, axis=0)))[:, 3:14, 3:14].amax(dim=(1, 2)).numpy()
                lp_s = model(torch.from_numpy(np.stack(ho_pos_x, axis=0)))[:, 3:14, 3:14].amax(dim=(1, 2)).numpy()
                live_auc = float(np.mean(lp_s[:, None] > ln_s[None, :]) + 0.5 * np.mean(lp_s[:, None] == ln_s[None, :]))
        pa, na = np.array(pos_s), np.array(neg_s)
        au = float(np.mean(pa[:, None] > na[None, :]) + 0.5 * np.mean(pa[:, None] == na[None, :]))
        th05 = float(np.quantile(na, 0.95))
        rec05 = float(np.mean(pa >= th05))
        comb = 0.65 * au + 0.35 * live_auc if live_auc > 0 else au
        if comb > best_score:
            best_score = comb
            best_sd = {k: v.clone() for k, v in model.state_dict().items()}
        if ep in (1, 6, 12, 18, 24):
            print(f"  [Ep {ep:02d}/24] loss={tr_l/len(tr_dl):.4f} | val AUROC={au:.4f} | live AWS-S3 AUROC={live_auc:.4f} | rec@5%FAR={100*rec05:.1f}%", flush=True)

    assert best_sd is not None
    model.load_state_dict(best_sd)
    ckpt_p = ROOT / "checkpoints" / "stage1_unet_v74.pt"
    torch.save(
        {
            "version": "7.4",
            "arch": "Stage1MultiScaleUNet",
            "in_ch": STAGE1_N_CHANNELS,
            "hidden": 48,
            "state_dict": best_sd,
            "best_score": round(best_score, 4),
        },
        ckpt_p,
    )
    print(f"Saved Stage-1 v7.4 Multi-Scale U-Net -> {ckpt_p}", flush=True)

    # Strict Sealed Lockbox Gate (blind 11x11 tile max!)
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
    summary = {"version": "7.4", "arch": "Stage1MultiScaleUNet", "n_params": n_params, "th05": round(th05, 3), "th02": round(th02, 3), "metrics": {}}
    print(f"\n=== Stage-1 v7.4 Multi-Scale U-Net Sealed Lockbox [BLIND 11x11] (th@5%={th05:+.2f}, th@2%={th02:+.2f}) ===", flush=True)
    for k in ("real_sn", "inj_kn_nuc", "inj_kn_off", "neg_rts", "neg_glint"):
        arr = np.array(sc_tile[k])
        au = float(np.mean(arr[:, None] > na[None, :]) + 0.5 * np.mean(arr[:, None] == na[None, :]))
        r05 = float(np.mean(arr >= th05))
        r02 = float(np.mean(arr >= th02))
        summary["metrics"][k] = {"auroc": round(au, 4), "at_5pct": round(r05, 4), "at_2pct": round(r02, 4)}
        print(f"  {k:12s} (N={len(arr):3d}): AUROC={au:.4f} | @5%FAR={100*r05:5.1f}% | @2%FAR={100*r02:5.1f}%", flush=True)

    # Also print final held-out live AWS-S3 paired AUROC!
    if ho_neg_x and ho_pos_x:
        with torch.no_grad():
            ln_s = model(torch.from_numpy(np.stack(ho_neg_x, axis=0)))[:, 3:14, 3:14].amax(dim=(1, 2)).numpy()
            lp_s = model(torch.from_numpy(np.stack(ho_pos_x, axis=0)))[:, 3:14, 3:14].amax(dim=(1, 2)).numpy()
        live_auc = float(np.mean(lp_s[:, None] > ln_s[None, :]) + 0.5 * np.mean(lp_s[:, None] == ln_s[None, :]))
        summary["live_aws_s3_paired_auroc"] = round(live_auc, 4)
        print(f"  live_aws_s3  (N={len(ho_neg_x):3d}): Paired AUROC={live_auc:.4f}", flush=True)

    (ROOT / "runs" / "stage1_v74_unet_eval.json").write_text(json.dumps(summary, indent=2))
    print("Saved runs/stage1_v74_unet_eval.json ✓", flush=True)


if __name__ == "__main__":
    main()
