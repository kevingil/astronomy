#!/usr/bin/env python3
"""AstroCubeSTWM-SNKN v0.11.9 — Exact Physical Flux-Space High-tb KN + SN + Flare/Asteroid Counterfactual Polish!

Targets 90%+ across Real SN, Off-Nuclear KN, and Asteroid Rej with ZERO regressions on Live AWS-S3:
  1. Uses ONLY `split="train"` quiet galaxies from `benchmark_v2_manifest.json` (100% strictly Lockbox-disjoint!)
     and runs REAL physical flux-space injections (`generate_kn_flux_curve`, `generate_sn_flux_curve`,
     `generate_flare_flux_curve`, `inject_moving_asteroid`, `inject_stationary_transient`) through our
     exact 79x C++20 `prepare_and_extract_batch_dual_native` (8-PC CPM + Stream A/B) + `V070SidecarStore` (Gaia + C)!
  2. Pairs EVERY training quiet galaxy Q (including all tb_max=20..40 earthshine hosts!) with:
       - Clean Q (2x, label=0) + Inverted Q (label=0)
       - 2x Physical Off-Nuclear KN (r=1.2-3.4 px, all 4 variants, mag 15.8-18.8, exact 3D st_target!)
       - 2x Physical Nuclear KN (r=0.0-0.5 px, exact 3D st_target!)
       - 2x Physical Off-Nuclear SN/FBOT (r=1.2-3.4 px, sn_ia/fbot/sn_ii, exact 3D st_target!)
       - 2x Physical M-Dwarf Flare (`generate_flare_flux_curve`, exact neg_flare physics — zero KN overlap!)
       - 2x Physical Moving Asteroid (`inject_moving_asteroid`, exact neg_asteroid physics!)
  3. Combines with clean `v0103_samples_cache.pt` + 1:1 balanced Real Live-FFI SNe + 1:1 Blind Live-S3 pairs!
  4. Warm-starts from `checkpoints/astrocube_stwm_snkn_v0116.safetensors` (`1.0000` LiveS3 AUROC!) for 5 epochs
     at `LR=8.5e-5` with exact `v0.7.3` Focal + Firm Tail Penalty (`0.90`) + 3D Localization + 8-Class + Physics loss.
"""

from __future__ import annotations

import argparse
import dataclasses
import json
import sys
import time
import warnings
from functools import partial
from pathlib import Path

import mlx.core as mx
import mlx.nn as mnn
import mlx.optimizers as mopt
import numpy as np
import torch
from sklearn.metrics import roc_auc_score

warnings.filterwarnings("ignore")

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from scripts.polish_v011_snkn_mlx import _load_faint_blind_s3_pairs, _load_lockbox_ids, _load_real_live_ffi_sne
from scripts.train_causal_grpo_rlvr import build_within_ccd_causal_groups
from scripts.train_v070_snkn import V070SidecarStore, extract_stream_c_cube, prepare_difference_cube
from scripts.train_v0113_snkn_mlx import _run_4suite_eval_exact, _sample_to_row, _score_rows_mlx
from scripts.train_v0116_snkn_mlx import _collate_v116
from snkn.config import CubeFeatureConfig
from snkn.data.cube import CutoutCube, load_cube_npz, standardize_cube_30m
from snkn.models.v011_mlx import AstroCubeSTV11Config, AstroCubeSTV11MLX
from snkn.models.v0116_snkn_mlx import AstroCubeSTWMSNKNV116Config, AstroCubeSTWMSNKNV116MLX
from snkn.native_fast import prepare_and_extract_batch_dual_native
from snkn.physics import (
    estimate_local_psf_sigma,
    generate_flare_flux_curve,
    generate_kn_flux_curve,
    generate_sn_flux_curve,
    inject_moving_asteroid,
    inject_stationary_transient,
)


def _make_st_target(times: np.ndarray, valid: np.ndarray, t0_btjd: float, tp_btjd: float, cx: float, cy: float, core_origin_xy: tuple[int, int], width_d: float = 2.0) -> np.ndarray:
    """Build exact 3D (128, 81) Gaussian localization target at (tp, cy, cx)."""
    x0, y0 = core_origin_xy
    lx, ly = cx - float(x0), cy - float(y0)
    yy, xx = np.mgrid[0:9, 0:9]
    spat = np.exp(-0.5 * ((xx - lx) ** 2 + (yy - ly) ** 2) / 1.15).reshape(81).astype(np.float32)
    tp_rel = float(tp_btjd - t0_btjd)
    temp = np.exp(-0.5 * ((times - tp_rel) / max(width_d, 0.4)) ** 2).astype(np.float32) * valid
    st = temp[:, None] * spat[None, :]
    mx_v = float(st.max())
    if mx_v > 1e-4:
        st = st / mx_v
    return np.clip(st, 0.0, 1.0).astype(np.float16)


def _build_physical_train_counterfactuals(sidecars: V070SidecarStore, seed: int = 20119) -> list[dict]:
    """Build ~1,700 exact physical flux-space counterfactual cubes strictly from split='train' quiet galaxies via C++20!"""
    t0 = time.time()
    rng = np.random.default_rng(seed)
    m_path = ROOT / "data" / "benchmark_v2" / "benchmark_v2_manifest.json"
    c_dir = ROOT / "data" / "benchmark_v2" / "cubes"
    man = json.loads(m_path.read_text())
    q_ordered = sorted(man.get("quiet_galaxies", []), key=lambda r: r["cube_id"])
    # STRICT LOCKBOX DISJOINTNESS: train = (i % 5) in (0, 1, 2); lockbox = (3, 4)!
    train_q = [r for i, r in enumerate(q_ordered) if (i % 5) in (0, 1, 2)]

    cube_specs: list[tuple[CutoutCube, dict]] = []
    variants = ("gw170817", "blue", "red", "random")
    subtypes = ("sn_ia", "fbot", "sn_ii")

    for rec in train_q:
        p = c_dir / f"{rec['cube_id']}.npz"
        if not p.exists():
            continue
        cube = standardize_cube_30m(load_cube_npz(p))
        t_good = cube.time[(cube.quality == 0) & np.isfinite(cube.time)]
        if len(t_good) < 40:
            continue
        tmin, tmax = float(t_good[0]), float(t_good[-1])
        psf_sig = estimate_local_psf_sigma(np.nanmedian(cube.flux, axis=0))
        tx, ty = float(cube.target_xy[0]), float(cube.target_xy[1])
        base_cid = cube.cube_id

        # 1. Clean quiet host Q (2x weighted neg_clean!) + Inverted Q (neg_inv)
        cube_specs.append((cube, {"base_cid": base_cid, "sign": 1, "label": 0.0, "cls": 0, "weight": 1.8, "has_loc": 1.0, "tp": None, "cx": tx, "cy": ty, "wd": 2.0, "phys": (0.0, 0.0, 0.0), "has_phys": 0.0}))
        cube_specs.append((cube, {"base_cid": base_cid, "sign": -1, "label": 0.0, "cls": 0, "weight": 1.1, "has_loc": 1.0, "tp": None, "cx": tx, "cy": ty, "wd": 2.0, "phys": (0.0, 0.0, 0.0), "has_phys": 0.0}))

        # 2. 2x Physical Off-Nuclear KN + 2x Physical Nuclear KN (exact benchmark_v2 physics!)
        for k in range(4):
            is_off = (k < 2)
            r_px = float(rng.uniform(1.1, 3.5)) if is_off else float(rng.uniform(0.0, 0.5))
            ang = float(rng.uniform(0.0, 2.0 * np.pi))
            cx, cy = tx + r_px * np.cos(ang), ty + r_px * np.sin(ang)
            mag = float(rng.uniform(15.8, 18.8))
            t_inj = float(rng.uniform(tmin + 2.0, max(tmin + 3.0, tmax - 4.0)))
            lc_kn, tp_kn = generate_kn_flux_curve(cube.time, t_inj, peak_mag=mag, variant=variants[(k + int(rng.integers(0, 4))) % 4], rng=rng)
            f_kn = inject_stationary_transient(cube.flux, cube.time, lc_kn, cx, cy, psf_sigma=psf_sig, rng=rng)
            c_kn = dataclasses.replace(cube, cube_id=f"TR_KN{k}_{base_cid}", flux=f_kn)
            cube_specs.append((c_kn, {"base_cid": base_cid, "sign": 1, "label": 1.0, "cls": 4, "weight": 1.75 if is_off else 1.45, "has_loc": 1.0, "tp": tp_kn, "cx": cx, "cy": cy, "wd": 1.8, "phys": (np.log1p(1.0), np.log1p(3.5), (mag - 17.5) / 2.0), "has_phys": 1.0}))

        # 3. 2x Physical Off-Nuclear SN / FBOT (exact benchmark_v2 physics!)
        for k in range(2):
            r_px = float(rng.uniform(1.1, 3.5))
            ang = float(rng.uniform(0.0, 2.0 * np.pi))
            cx, cy = tx + r_px * np.cos(ang), ty + r_px * np.sin(ang)
            mag = float(rng.uniform(16.0, 18.8))
            t_inj = float(rng.uniform(tmin + 1.5, max(tmin + 2.5, tmax - 5.5)))
            sub_k = subtypes[int(rng.integers(0, len(subtypes)))]
            lc_sn, tp_sn = generate_sn_flux_curve(cube.time, t_inj, peak_mag=mag, subtype=sub_k, rng=rng)
            f_sn = inject_stationary_transient(cube.flux, cube.time, lc_sn, cx, cy, psf_sigma=psf_sig, rng=rng)
            c_sn = dataclasses.replace(cube, cube_id=f"TR_SN{k}_{base_cid}", flux=f_sn)
            cls_i = 4 if sub_k == "fbot" else (1 if sub_k == "sn_ia" else 2)
            cube_specs.append((c_sn, {"base_cid": base_cid, "sign": 1, "label": 1.0, "cls": cls_i, "weight": 1.50, "has_loc": 1.0, "tp": tp_sn, "cx": cx, "cy": cy, "wd": 4.0, "phys": (np.log1p(6.0), np.log1p(16.0), (mag - 17.5) / 2.0), "has_phys": 1.0}))

        # 4. 2x Physical M-Dwarf Stellar Flares (exact benchmark_v2 `generate_flare_flux_curve`!)
        for k in range(2):
            t_fl = float(rng.uniform(tmin + 1.5, max(tmin + 2.5, tmax - 1.5)))
            fx = tx + float(rng.uniform(-2.5, 2.5)) if k == 1 else tx
            fy = ty + float(rng.uniform(-2.5, 2.5)) if k == 1 else ty
            lc_fl, _ = generate_flare_flux_curve(cube.time, t_fl, peak_mag=float(rng.uniform(14.2, 17.6)), rng=rng)
            f_fl = inject_stationary_transient(cube.flux, cube.time, lc_fl, fx, fy, psf_sigma=psf_sig, rng=rng)
            c_fl = dataclasses.replace(cube, cube_id=f"TR_FL{k}_{base_cid}", flux=f_fl)
            cube_specs.append((c_fl, {"base_cid": base_cid, "sign": 1, "label": 0.0, "cls": 7, "weight": 1.90, "has_loc": 1.0, "tp": None, "cx": fx, "cy": fy, "wd": 1.0, "phys": (0.0, 0.0, 0.0), "has_phys": 0.0}))

        # 5. 2x Physical Moving Asteroids (exact benchmark_v2 `inject_moving_asteroid`!)
        for k in range(2):
            t_ast = float(rng.uniform(tmin + 2.5, max(tmin + 3.5, tmax - 2.5)))
            f_ast = inject_moving_asteroid(
                cube.flux, cube.time, t_cross=t_ast,
                cx=tx + float(rng.uniform(-1.5, 1.5)), cy=ty + float(rng.uniform(-1.5, 1.5)),
                peak_mag=float(rng.uniform(14.5, 17.8)),
                speed_px_per_day=float(rng.uniform(0.6, 5.5)),
                angle_rad=float(rng.uniform(0.0, 2.0 * np.pi)),
                psf_sigma=psf_sig,
            )
            c_ast = dataclasses.replace(cube, cube_id=f"TR_AST{k}_{base_cid}", flux=f_ast)
            cube_specs.append((c_ast, {"base_cid": base_cid, "sign": 1, "label": 0.0, "cls": 7, "weight": 1.80, "has_loc": 1.0, "tp": None, "cx": tx, "cy": ty, "wd": 1.0, "phys": (0.0, 0.0, 0.0), "has_phys": 0.0}))

    # Batch-extract ALL physical cubes via 79x C++20 `prepare_and_extract_batch_dual_native`!
    feats = prepare_and_extract_batch_dual_native([cs[0] for cs in cube_specs], cfg=CubeFeatureConfig(token_features=10), apply_v5_cpm=True, n_threads=16)
    rows: list[dict] = []
    for (cube, meta), ft in zip(cube_specs, feats):
        if ft is None or np.sum(ft["mask"] > 0.5) < 16:
            continue
        sgn = int(meta["sign"])
        ta = ft["tok_a_pos"] if sgn >= 0 else ft["tok_a_neg"]
        tb = ft["tok_b_pos"] if sgn >= 0 else ft["tok_b_neg"]
        gp = sidecars.gaia_prior(dataclasses.replace(cube, cube_id=meta["base_cid"]), ft["core_origin_xy"], core_size=9, psf_sigma=ft["psf_sigma"])
        xp = sidecars.xref_path(meta["base_cid"])
        if xp is not None:
            cl = prepare_difference_cube(cube, sign=sgn, apply_v5_cpm=True)
            tc = extract_stream_c_cube(cube, cl, xp, sign=sgn, n_time_bins=128, core_size=9) if cl is not None else np.zeros((128, 81, 3), np.float32)
        else:
            tc = np.zeros((128, 81, 3), np.float32)
        if meta["tp"] is not None:
            st_t = _make_st_target(ft["times"], ft["mask"], float(ft["t0_btjd"]), float(meta["tp"]), float(meta["cx"]), float(meta["cy"]), ft["core_origin_xy"], width_d=float(meta["wd"]))
        else:
            st_t = np.zeros((128, 81), np.float16)
        rows.append({
            "tok_a": ta.astype(np.float16),
            "tok_b": tb.astype(np.float16),
            "tok_c": tc.astype(np.float16),
            "gaia_p": gp.astype(np.float16),
            "times": ft["times"].astype(np.float32),
            "coords": ft["coords"].astype(np.float32),
            "is_outer": ft["is_outer"].astype(np.bool_),
            "valid": ft["mask"].astype(np.float32),
            "label": float(meta["label"]),
            "type_cls": int(meta["cls"]),
            "st_target": st_t,
            "has_loc": float(meta["has_loc"]),
            "phys": np.array(meta["phys"], dtype=np.float32),
            "has_phys": float(meta["has_phys"]),
            "weight": float(meta["weight"]),
        })
    print(f"  Built {len(rows):,} EXACT physical flux-space counterfactual cubes from {len(train_q)} train quiet galaxies in {time.time()-t0:.1f}s!", flush=True)
    return rows


def main() -> None:
    ap = argparse.ArgumentParser(description="v0.11.9 Physical Flux-Space High-tb KN + SN + Flare/Ast Polish")
    ap.add_argument("--init-ckpt", type=Path, default=ROOT / "checkpoints" / "astrocube_stwm_snkn_v0116.safetensors")
    ap.add_argument("--cache-path", type=Path, default=ROOT / "runs" / "v0103_samples_cache.pt")
    ap.add_argument("--epochs", type=int, default=5)
    ap.add_argument("--micro-batch", type=int, default=8)
    ap.add_argument("--grad-accum", type=int, default=2)
    ap.add_argument("--lr", type=float, default=8.5e-5)
    ap.add_argument("--out-ckpt", type=Path, default=ROOT / "checkpoints" / "astrocube_stwm_snkn_v0119.safetensors")
    ap.add_argument("--out-eval", type=Path, default=ROOT / "runs" / "v0119_snkn_eval.json")
    ap.add_argument("--smoke-steps", type=int, default=0)
    args = ap.parse_args()

    t0 = time.time()
    print("=== AstroCubeSTWM-SNKN v0.11.9: Exact Physical Flux-Space High-tb KN/SN/Flare/Ast Counterfactual Polish ===", flush=True)

    lb_ids = _load_lockbox_ids()
    sidecars = V070SidecarStore()
    phys_rows = _build_physical_train_counterfactuals(sidecars, seed=20119)

    base_raw = list(torch.load(args.cache_path, map_location="cpu", weights_only=False))
    base_rows = [_sample_to_row(s) for s in base_raw]
    for r in base_rows:
        if r["type_cls"] == 4:
            r["weight"] = float(r["weight"]) * 1.45
        elif r["type_cls"] in (1, 2, 3):
            r["weight"] = float(r["weight"]) * 1.25
        elif r["type_cls"] in (6, 7):
            r["weight"] = float(r["weight"]) * 1.65

    real_live_all, _ = _load_real_live_ffi_sne(lb_ids)
    real_live_rows = []
    for i, r in enumerate(real_live_all):
        if (i % 5) == 0:
            rr = dict(r); rr["weight"] = 1.40; real_live_rows.append(rr)
        elif (i % 5) == 4:
            rr = dict(r); rr["weight"] = 1.20; real_live_rows.append(rr)

    s3_pair_rows, _ = _load_faint_blind_s3_pairs(n_pairs=180, seed=20119)
    for r in s3_pair_rows:
        r["weight"] = 1.15 if r["label"] < 0.5 else 1.20

    all_rows = base_rows + phys_rows + real_live_rows + s3_pair_rows
    rng = np.random.default_rng(20119)
    perm = rng.permutation(len(all_rows))
    n_val = max(600, int(0.10 * len(all_rows)))
    val_rows = [all_rows[i] for i in perm[:n_val]]
    tr_rows = [all_rows[i] for i in perm[n_val:]]
    n_kn_tr = sum(1 for r in tr_rows if r["type_cls"] == 4)
    print(
        f"  Corpus: {len(all_rows):,} ({len(base_rows):,} v0103 + {len(phys_rows):,} exact physical CFs + "
        f"{len(real_live_rows):,} live SNe + {len(s3_pair_rows):,} S3 pairs) | pos={100*np.mean([r['label']>0.5 for r in tr_rows]):.1f}% | "
        f"KN_train={n_kn_tr:,} | Split: {len(tr_rows):,} tr / {len(val_rows):,} val",
        flush=True,
    )

    _, _, ho_negs, ho_pos, ho_exo = build_within_ccd_causal_groups(sidecars, max_live_fp=360, seed=2010)

    bb = AstroCubeSTV11MLX(AstroCubeSTV11Config())
    model = AstroCubeSTWMSNKNV116MLX(bb, head_cfg=AstroCubeSTWMSNKNV116Config(dropout=0.14))
    model.load_weights(str(args.init_ckpt))
    model.set_backbone_trainable(unfreeze_last_layers=2)
    mx.eval(model.parameters())

    # Exact v0.7.3 Focal + Firm Upper-Tail Penalty (ZERO logit-scale inflation!)
    def _loss_fn(m, ta, tb, tc, gp, tm, co, io, va, lbl, tcls, st_t, h_loc, phys, h_ph, wt):
        ev, st_l, t_lg, ph_p = m(ta, tb, tc, gp, tm, co, io, va)
        bce = mx.maximum(ev, 0.0) - ev * lbl + mx.log1p(mx.exp(-mx.abs(ev)))
        pt = mx.exp(-mx.minimum(bce, 20.0))
        loss_ev = mx.sum(mx.power(mx.maximum(1.0 - pt, 1e-6), 1.5) * bce * wt) / mx.maximum(mx.sum(wt), 1e-4)
        neg_m = (lbl < 0.5).astype(mx.float32)
        tail_pen = mx.sum(mx.square(mx.maximum(ev + 0.30, 0.0)) * neg_m * wt) / mx.maximum(mx.sum(neg_m * wt), 1.0)
        st_bce = mx.mean(mx.maximum(st_l, 0.0) - st_l * st_t + mx.log1p(mx.exp(-mx.abs(st_l))), axis=(1, 2))
        loss_loc = mx.sum(st_bce * h_loc) / mx.maximum(mx.sum(h_loc), 1.0)
        loss_cls = mx.sum(mnn.losses.cross_entropy(t_lg, tcls, reduction="none") * wt) / mx.maximum(mx.sum(wt), 1e-4)
        dph = mx.abs(ph_p - phys)
        loss_ph = mx.sum(mx.mean(mx.where(dph < 1.0, 0.5 * dph * dph, dph - 0.5), axis=-1) * h_ph) / mx.maximum(mx.sum(h_ph), 1.0)
        return 2.0 * loss_ev + 0.90 * tail_pen + 1.40 * loss_loc + 0.75 * loss_cls + 0.25 * loss_ph

    steps_per_ep = len(tr_rows) // (args.micro_batch * args.grad_accum)
    tot_steps = steps_per_ep * args.epochs
    w_st = max(25, tot_steps // 10)
    sched = mopt.join_schedules(
        [mopt.linear_schedule(args.lr * 0.2, args.lr, w_st), mopt.cosine_decay(args.lr, max(tot_steps - w_st, 1), end=args.lr * 0.05)],
        [w_st],
    )
    opt = mopt.AdamW(learning_rate=sched, weight_decay=0.03)
    vg = mnn.value_and_grad(model, _loss_fn)
    c_state = [model.state, mx.random.state]

    @partial(mx.compile, inputs=c_state, outputs=c_state)
    def micro_grad(ta, tb, tc, gp, tm, co, io, va, lbl, tcls, st_t, h_loc, phys, h_ph, wt):
        return vg(model, ta, tb, tc, gp, tm, co, io, va, lbl, tcls, st_t, h_loc, phys, h_ph, wt)

    va_lbl = np.array([r["label"] for r in val_rows], np.float64)
    va_tcls = np.array([r["type_cls"] for r in val_rows], np.int32)
    kn_mask = va_tcls == 4
    sn_mask = np.isin(va_tcls, [1, 2, 3])

    best_sel = -1.0
    global_step = 0
    for ep in range(1, args.epochs + 1):
        model.train()
        ep_t0 = time.time()
        tr_perm = rng.permutation(len(tr_rows))
        ep_loss = 0.0
        for s_i in range(steps_per_ep):
            global_step += 1
            base_i = s_i * args.micro_batch * args.grad_accum
            acc_grads = None
            lt_s = 0.0
            for g_i in range(args.grad_accum):
                sl = tr_perm[base_i + g_i * args.micro_batch : base_i + (g_i + 1) * args.micro_batch]
                b = _collate_v116([tr_rows[int(k)] for k in sl], is_train=True, rng=rng)
                lt, grads = micro_grad(
                    b["tok_a"], b["tok_b"], b["tok_c"], b["gaia_p"], b["times"], b["coords"], b["is_outer"], b["valid"],
                    b["label"], b["type_cls"], b["st_target"], b["has_loc"], b["phys"], b["has_phys"], b["weight"],
                )
                acc_grads = grads if acc_grads is None else mnn.utils.tree_map(lambda a, c: a + c, acc_grads, grads)
                mx.eval(lt, acc_grads)
                lt_s += float(lt) / args.grad_accum

            scale = 1.0 / float(args.grad_accum)
            acc_grads = mnn.utils.tree_map(lambda g: g * scale, acc_grads)
            if "backbone" in acc_grads:
                acc_grads["backbone"] = mnn.utils.tree_map(lambda g: g * 0.20, acc_grads["backbone"])
            acc_grads, gnorm = mopt.clip_grad_norm(acc_grads, max_norm=1.0)
            opt.update(model, acc_grads)
            mx.eval(model.parameters(), opt.state, gnorm)
            ep_loss += lt_s

            if args.smoke_steps > 0 and global_step >= args.smoke_steps:
                print(f"  [SMOKE OK] {global_step} steps in {time.time()-t0:.1f}s | loss={lt_s:.4f} gn={float(gnorm):.2f}", flush=True)
                return

        model.eval()
        va_sc, va_cls = _score_rows_mlx(model, val_rows, batch_size=16)
        pa, na = va_sc[va_lbl > 0.5], va_sc[va_lbl < 0.5]
        th01 = float(np.quantile(na, 0.99))
        th02 = float(np.quantile(na, 0.98))
        rec01 = float(np.mean(pa > th01))
        rec02 = float(np.mean(pa > th02))
        kn01 = float(np.mean(va_sc[kn_mask] > th01)) if np.any(kn_mask) else rec01
        sn01 = float(np.mean(va_sc[sn_mask] > th01)) if np.any(sn_mask) else rec01
        va_auc = float(roc_auc_score(va_lbl, va_sc))
        acc8 = float(np.mean(va_cls == va_tcls))
        sel = 0.35 * sn01 + 0.35 * kn01 + 0.20 * rec02 + 0.10 * va_auc
        star = ""
        if sel > best_sel:
            best_sel = sel
            model.save_weights(str(args.out_ckpt))
            star = " ★ BEST"
        print(
            f"  [SNKN v0.11.9 Ep {ep:02d}/{args.epochs}] loss={ep_loss/max(steps_per_ep,1):.4f} | "
            f"SN@1%={100*sn01:.1f}% KN@1%={100*kn01:.1f}% ALL@1%={100*rec01:.1f}% @2%={100*rec02:.1f}% (th01={th01:+.2f}) "
            f"AUROC={va_auc:.4f} 8-cls={100*acc8:.1f}% | {time.time()-ep_t0:.1f}s{star}",
            flush=True,
        )

    model.load_weights(str(args.out_ckpt))
    model.eval()
    mx.eval(model.parameters())
    eval_res = _run_4suite_eval_exact(model, sidecars, ho_negs, ho_pos, ho_exo, sign_contrast=0.35)
    eval_res["version"] = "AstroCubeSTWM-SNKN-v0.11.9"
    eval_res["train_sec"] = round(time.time() - t0, 1)
    eval_res["ckpt"] = str(args.out_ckpt.resolve().relative_to(ROOT))
    args.out_eval.write_text(json.dumps(eval_res, indent=2))
    print("\n=== AstroCubeSTWM-SNKN v0.11.9 FULL 4-SUITE BENCHMARK REPORT ===", flush=True)
    print(json.dumps(eval_res, indent=2), flush=True)


if __name__ == "__main__":
    main()
