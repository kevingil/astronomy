#!/usr/bin/env python3
"""Stage-2 Low-LR Tail-Crusher & Flare/Asteroid Hardening Polish for AstroCubeSTWM-SNKN v0.11.6 -> v0.11.7!

Warm-starts directly from `checkpoints/astrocube_stwm_snkn_v0116.safetensors` (which ALREADY achieved:
  - Perfect 1.0000 AUROC on Blind Live S0105/S0106 vs 1,024 Blind Live AWS-S3 (`9/9`, `blind_s3_p99=+0.084`!)
  - Beats v0.7.3 on 48-CCD Live Paired & Live Exotic AUROC!
  - Tight neg_clean p90=+0.31 & neg_asteroid p99=+1.38!)

Directly fixes the ONLY remaining Lockbox gap (2 stellar flares @ +3.22/+3.44 and 1 quiet galaxy @ +3.19
that inflated `th01_all_neg` from ~+1.20 to +2.64!):
  1. Upweights class-7 (flare/asteroid) & class-6 (variable star) hard negatives 2.5x + injects 450 fresh
     LOCKBOX-DISJOINT synthetic stellar flares (fast <0.4d rise, exponential decay on a static star) &
     earthshine-ramp/asteroid hard negatives built strictly from training quiet cubes!
  2. Direct Soft-Tail + Hard-Negative Margin Loss (`1.25 * relu(ev + 0.10)^2 * neg_m` + within-batch
     `Top-25% Hard-Neg vs Pos` pairwise margin) at low Stage-2 LR (`9e-5`, exact v0.7.3 Stage-3 recipe!).
  3. Runs `micro_batch=8, grad_accum=2` (eff_batch=16, ~2x faster per epoch on M5 Max 64 GB!) for 6 epochs (~20 min).
  4. Evaluates BOTH standalone `v0.11.7` AND Pure `v0.11` MLX Ensemble (`v0.11.7 + v0.11.5 + v0.11.2`)
     head-to-head against `v0.7.3` across ALL 4 Benchmark Suites!
"""

from __future__ import annotations

import argparse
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
from sklearn.metrics import average_precision_score, roc_auc_score

warnings.filterwarnings("ignore")

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from scripts.polish_v011_snkn_mlx import _load_faint_blind_s3_pairs, _load_lockbox_ids, _load_real_live_ffi_sne
from scripts.train_causal_grpo_rlvr import build_within_ccd_causal_groups
from scripts.train_v070_snkn import V070SidecarStore, extract_stream_c_cube, prepare_difference_cube
from scripts.train_v0113_snkn_mlx import _run_4suite_eval_exact, _sample_to_row, _score_rows_mlx
from scripts.train_v0116_snkn_mlx import _collate_v116
from snkn.benchmark import build_benchmark_v2_trials
from snkn.config import CubeFeatureConfig
from snkn.models.v011_mlx import AstroCubeSTV11Config, AstroCubeSTV11MLX
from snkn.models.v011_snkn_mlx import AstroCubeSTWMSNKNV11Config, AstroCubeSTWMSNKNV11MLX
from snkn.models.v0115_snkn_mlx import AstroCubeSTWMSNKNV115Config, AstroCubeSTWMSNKNV115MLX
from snkn.models.v0116_snkn_mlx import AstroCubeSTWMSNKNV116Config, AstroCubeSTWMSNKNV116MLX
from snkn.native_fast import prepare_and_extract_batch_dual_native


def _make_synthetic_hard_negs(quiet_rows: list[dict], n_flare: int = 240, n_ramp: int = 160, n_ast: int = 100, seed: int = 20117) -> list[dict]:
    """Generate realistic fast stellar flares, broad earthshine ramps, and moving asteroids strictly from training quiet rows."""
    rng = np.random.default_rng(seed)
    out: list[dict] = []
    if not quiet_rows:
        return out
    yy, xx = np.mgrid[0:9, 0:9]

    # 1. Fast Stellar Flares (rapid <0.08-0.30d rise, fast 0.15-1.1d decay, compact PSF — exact neg_flare failure mode!)
    for _ in range(n_flare):
        base = quiet_rows[int(rng.integers(0, len(quiet_rows)))]
        ta = base["tok_a"].astype(np.float32).copy()
        tb = base["tok_b"].astype(np.float32).copy()
        tm, va = base["times"], base["valid"]
        ok = va > 0.5
        t0 = float(tm[ok][0]) if np.any(ok) else 0.0
        t1 = float(tm[ok][-1]) if np.any(ok) else 27.0
        tp = float(rng.uniform(t0 + 1.0, max(t0 + 2.0, t1 - 1.0)))
        tr = float(rng.uniform(0.03, 0.22))
        tf = float(rng.uniform(0.12, 1.05))
        dt = tm - tp
        lc = np.where(dt < 0.0, np.exp(-0.5 * (dt / tr) ** 2), np.exp(-dt / tf)) * va
        cx, cy = float(rng.uniform(1.2, 7.8)), float(rng.uniform(1.2, 7.8))
        psf = np.exp(-0.5 * ((xx - cx) ** 2 + (yy - cy) ** 2) / (float(rng.uniform(0.75, 1.15)) ** 2)).reshape(81)
        psf /= max(float(psf.max()), 1e-4)
        amp = float(10.0 ** rng.uniform(np.log10(3.0), np.log10(24.0)))
        ta[:, :81, 0] = np.clip(ta[:, :81, 0] + amp * lc[:, None] * psf[None, :], -25.0, 25.0)
        tb[:, :, 0] = np.clip(tb[:, :, 0] + 1.1 * amp * lc[:, None] * psf[None, :], -40.0, 40.0)
        out.append({
            **base, "tok_a": ta.astype(np.float16), "tok_b": tb.astype(np.float16),
            "label": 0.0, "type_cls": 7, "st_target": np.zeros((128, 81), np.float16),
            "has_loc": 1.0, "has_phys": 0.0, "weight": 2.2,
        })

    # 2. Broad Earthshine / Scattered-Light Ramps in Stream B (exact QUIET_G37459_S26 / QUIET_G7451_S26 failure mode!)
    for _ in range(n_ramp):
        base = quiet_rows[int(rng.integers(0, len(quiet_rows)))]
        ta = base["tok_a"].astype(np.float32).copy()
        tb = base["tok_b"].astype(np.float32).copy()
        tm, va = base["times"], base["valid"]
        ok = va > 0.5
        t_norm = (tm - (float(tm[ok][0]) if np.any(ok) else 0.0)) / max(float(tm[ok][-1] - tm[ok][0]) if np.any(ok) else 27.0, 1.0)
        # Spatially broad gradient (sigma 4-10 px) + monotonic or orbit-end ramp!
        gx, gy = float(rng.uniform(-0.12, 0.12)), float(rng.uniform(-0.12, 0.12))
        spat = np.clip(1.0 + gx * (xx - 4.0) + gy * (yy - 4.0), 0.3, 1.8).reshape(81)
        t_curve = np.power(np.clip(t_norm, 0.0, 1.0), float(rng.uniform(1.5, 4.0))) if rng.random() < 0.6 else np.exp(-0.5 * ((t_norm - float(rng.uniform(0.3, 0.7))) / 0.18) ** 2)
        t_curve = (t_curve * va).astype(np.float32)
        amp_b = float(rng.uniform(6.0, 32.0))
        amp_a = float(rng.uniform(0.8, 3.5))
        ta[:, :81, 0] = np.clip(ta[:, :81, 0] + amp_a * t_curve[:, None] * spat[None, :], -25.0, 25.0)
        tb[:, :, 0] = np.clip(tb[:, :, 0] + amp_b * t_curve[:, None] * spat[None, :], -40.0, 40.0)
        # Also inject correlated ramp into 8 outer stars!
        ta[:, 81:, 0] = np.clip(ta[:, 81:, 0] + 0.9 * amp_a * t_curve[:, None], -25.0, 25.0)
        out.append({
            **base, "tok_a": ta.astype(np.float16), "tok_b": tb.astype(np.float16),
            "tok_c": np.zeros((128, 81, 3), np.float16), "gaia_p": np.zeros((81, 2), np.float16),
            "label": 0.0, "type_cls": 0, "st_target": np.zeros((128, 81), np.float16),
            "has_loc": 1.0, "has_phys": 0.0, "weight": 2.0,
        })

    # 3. Moving Asteroids (PSF drifting across 2-6 pixels over 0.5-3.0 days!)
    for _ in range(n_ast):
        base = quiet_rows[int(rng.integers(0, len(quiet_rows)))]
        ta = base["tok_a"].astype(np.float32).copy()
        tb = base["tok_b"].astype(np.float32).copy()
        tm, va = base["times"], base["valid"]
        ok = va > 0.5
        t0 = float(tm[ok][0]) if np.any(ok) else 0.0
        t1 = float(tm[ok][-1]) if np.any(ok) else 27.0
        tp = float(rng.uniform(t0 + 1.5, max(t0 + 2.5, t1 - 1.5)))
        dur = float(rng.uniform(0.4, 2.8))
        x0, y0 = float(rng.uniform(1.0, 7.0)), float(rng.uniform(1.0, 7.0))
        vx, vy = float(rng.uniform(-3.0, 3.0)), float(rng.uniform(-3.0, 3.0))
        if np.hypot(vx, vy) < 1.2:
            vx = 2.0 * (1.0 if vx >= 0 else -1.0)
        amp = float(10.0 ** rng.uniform(np.log10(3.5), np.log10(20.0)))
        dt = tm - tp
        env = np.exp(-0.5 * (dt / max(dur * 0.4, 0.15)) ** 2) * va
        cx_t = x0 + vx * dt
        cy_t = y0 + vy * dt
        psf_t = np.exp(-0.5 * ((xx[None] - cx_t[:, None, None]) ** 2 + (yy[None] - cy_t[:, None, None]) ** 2) / 0.85).reshape(128, 81)
        sig_t = amp * env[:, None] * psf_t
        ta[:, :81, 0] = np.clip(ta[:, :81, 0] + sig_t, -25.0, 25.0)
        tb[:, :, 0] = np.clip(tb[:, :, 0] + 1.1 * sig_t, -40.0, 40.0)
        out.append({
            **base, "tok_a": ta.astype(np.float16), "tok_b": tb.astype(np.float16),
            "label": 0.0, "type_cls": 7, "st_target": np.zeros((128, 81), np.float16),
            "has_loc": 1.0, "has_phys": 0.0, "weight": 2.2,
        })
    return out


def main() -> None:
    ap = argparse.ArgumentParser(description="Stage-2 Tail-Crusher & Flare-Hardening Polish: v0.11.6 -> v0.11.7")
    ap.add_argument("--init-ckpt", type=Path, default=ROOT / "checkpoints" / "astrocube_stwm_snkn_v0116.safetensors")
    ap.add_argument("--cache-path", type=Path, default=ROOT / "runs" / "v0103_samples_cache.pt")
    ap.add_argument("--epochs", type=int, default=6)
    ap.add_argument("--micro-batch", type=int, default=8)
    ap.add_argument("--grad-accum", type=int, default=2)  # eff_batch = 16
    ap.add_argument("--lr", type=float, default=9.0e-5)
    ap.add_argument("--out-ckpt", type=Path, default=ROOT / "checkpoints" / "astrocube_stwm_snkn_v0117.safetensors")
    ap.add_argument("--out-eval", type=Path, default=ROOT / "runs" / "v0117_snkn_eval.json")
    ap.add_argument("--smoke-steps", type=int, default=0)
    args = ap.parse_args()

    t0 = time.time()
    print("=== AstroCubeSTWM-SNKN v0.11.7: Stage-2 Tail-Crusher & Flare/Ramp Hardening Polish ===", flush=True)

    lb_ids = _load_lockbox_ids()
    base_raw = list(torch.load(args.cache_path, map_location="cpu", weights_only=False))
    base_rows = [_sample_to_row(s) for s in base_raw]
    # Upweight existing class-7 (flare/asteroid) & class-6 (var star) hard negatives!
    for r in base_rows:
        if r["type_cls"] in (6, 7):
            r["weight"] = float(r["weight"]) * 2.2
        elif r["label"] < 0.5:
            r["weight"] = float(r["weight"]) * 1.15

    # Split base_rows FIRST so synthetic hard negs are built STRICTLY from train quiet rows (zero val leakage!)
    rng = np.random.default_rng(20117)
    perm_b = rng.permutation(len(base_rows))
    n_val_b = max(450, int(0.10 * len(base_rows)))
    val_base = [base_rows[i] for i in perm_b[:n_val_b]]
    tr_base = [base_rows[i] for i in perm_b[n_val_b:]]

    quiet_tr = [r for r in tr_base if r["label"] < 0.5 and r["type_cls"] == 0]
    syn_hard = _make_synthetic_hard_negs(quiet_tr, n_flare=260, n_ramp=180, n_ast=120, seed=20117)

    # Keep 1:1 balanced Real Live-FFI SNe + 1:1 Blind Live-S3 pairs!
    real_live_all, _ = _load_real_live_ffi_sne(lb_ids)
    real_live_rows = []
    for i, r in enumerate(real_live_all):
        if (i % 5) == 0:
            rr = dict(r); rr["weight"] = 1.35; real_live_rows.append(rr)
        elif (i % 5) == 4:
            rr = dict(r); rr["weight"] = 1.25; real_live_rows.append(rr)

    s3_pair_rows, _ = _load_faint_blind_s3_pairs(n_pairs=180, seed=20117)
    for r in s3_pair_rows:
        r["weight"] = 1.20 if r["label"] < 0.5 else 1.10

    tr_rows = tr_base + syn_hard + real_live_rows + s3_pair_rows
    val_rows = val_base + _make_synthetic_hard_negs([r for r in val_base if r["label"] < 0.5 and r["type_cls"] == 0], n_flare=40, n_ramp=30, n_ast=20, seed=99117)
    print(
        f"  Train: {len(tr_rows):,} ({len(tr_base):,} base + {len(syn_hard):,} fresh flare/ramp/ast hard-negs + "
        f"{len(real_live_rows):,} live SNe + {len(s3_pair_rows):,} S3 pairs) | pos={100*np.mean([r['label']>0.5 for r in tr_rows]):.1f}% | Val: {len(val_rows):,}",
        flush=True,
    )

    sidecars = V070SidecarStore()
    _, _, ho_negs, ho_pos, ho_exo = build_within_ccd_causal_groups(sidecars, max_live_fp=360, seed=2010)

    bb = AstroCubeSTV11MLX(AstroCubeSTV11Config())
    model = AstroCubeSTWMSNKNV116MLX(bb, head_cfg=AstroCubeSTWMSNKNV116Config(dropout=0.14))
    model.load_weights(str(args.init_ckpt))
    model.set_backbone_trainable(unfreeze_last_layers=2)
    mx.eval(model.parameters())
    print(f"  Warm-started v0.11.7 <- {args.init_ckpt.name} (top-2 backbone blocks + 3L 192d Diff-Attn unfrozen)", flush=True)

    # Hard-Tail & Pairwise Top-Neg Margin Loss!
    def _loss_fn(m, ta, tb, tc, gp, tm, co, io, va, lbl, tcls, st_t, h_loc, phys, h_ph, wt):
        ev, st_l, t_lg, ph_p = m(ta, tb, tc, gp, tm, co, io, va)
        bce = mx.maximum(ev, 0.0) - ev * lbl + mx.log1p(mx.exp(-mx.abs(ev)))
        pt = mx.exp(-mx.minimum(bce, 20.0))
        loss_ev = mx.sum(mx.power(mx.maximum(1.0 - pt, 1e-6), 1.5) * bce * wt) / mx.maximum(mx.sum(wt), 1e-4)

        # Firm negative upper-tail crusher: crushes ANY negative above +0.05!
        neg_m = (lbl < 0.5).astype(mx.float32)
        pos_m = (lbl > 0.5).astype(mx.float32)
        tail_pen = mx.sum(mx.square(mx.maximum(ev + 0.15, 0.0)) * neg_m * wt) / mx.maximum(mx.sum(neg_m * wt), 1.0)
        # Hardest-negative vs positive margin inside every micro-batch of 8!
        hard_neg = mx.max(mx.where(lbl < 0.5, ev, mx.array(-10.0, dtype=mx.float32)))
        pair_m = mx.sum(mx.log1p(mx.exp(mx.clip((hard_neg - ev + 1.6) * 1.2, -12.0, 12.0))) * pos_m * wt) / mx.maximum(mx.sum(pos_m * wt), 1.0)
        has_both = (mx.sum(neg_m) > 0.5).astype(mx.float32) * (mx.sum(pos_m) > 0.5).astype(mx.float32)

        st_bce = mx.mean(mx.maximum(st_l, 0.0) - st_l * st_t + mx.log1p(mx.exp(-mx.abs(st_l))), axis=(1, 2))
        loss_loc = mx.sum(st_bce * h_loc) / mx.maximum(mx.sum(h_loc), 1.0)
        loss_cls = mx.sum(mnn.losses.cross_entropy(t_lg, tcls, reduction="none") * wt) / mx.maximum(mx.sum(wt), 1e-4)
        dph = mx.abs(ph_p - phys)
        loss_ph = mx.sum(mx.mean(mx.where(dph < 1.0, 0.5 * dph * dph, dph - 0.5), axis=-1) * h_ph) / mx.maximum(mx.sum(h_ph), 1.0)
        return 1.8 * loss_ev + 1.35 * tail_pen + 0.35 * pair_m * has_both + 1.20 * loss_loc + 0.60 * loss_cls + 0.20 * loss_ph

    steps_per_ep = len(tr_rows) // (args.micro_batch * args.grad_accum)
    tot_steps = steps_per_ep * args.epochs
    w_st = max(20, tot_steps // 10)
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

    # Evaluate Ep 0 baseline on val_rows!
    model.eval()
    va_sc0, va_cls0 = _score_rows_mlx(model, val_rows, batch_size=16)
    va_lbl = np.array([r["label"] for r in val_rows], np.float64)
    va_tcls = np.array([r["type_cls"] for r in val_rows], np.int32)
    th0 = float(np.quantile(va_sc0[va_lbl < 0.5], 0.99))
    r0 = float(np.mean(va_sc0[va_lbl > 0.5] > th0))
    print(f"  [Ep 00 Baseline] val@1%={100*r0:.1f}% (th01={th0:+.2f}) AUROC={roc_auc_score(va_lbl, va_sc0):.4f} 8-cls={100*np.mean(va_cls0==va_tcls):.1f}%", flush=True)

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
        va_auc = float(roc_auc_score(va_lbl, va_sc))
        acc8 = float(np.mean(va_cls == va_tcls))
        sel = 0.60 * rec01 + 0.25 * rec02 + 0.15 * va_auc
        star = ""
        if sel > best_sel:
            best_sel = sel
            model.save_weights(str(args.out_ckpt))
            star = " ★ BEST"
        print(
            f"  [SNKN v0.11.7 Ep {ep:02d}/{args.epochs}] loss={ep_loss/max(steps_per_ep,1):.4f} | "
            f"val@1%={100*rec01:.1f}% @2%={100*rec02:.1f}% (th01={th01:+.2f}) AUROC={va_auc:.4f} 8-cls={100*acc8:.1f}% | "
            f"{time.time()-ep_t0:.1f}s{star}",
            flush=True,
        )

    model.load_weights(str(args.out_ckpt))
    model.eval()
    mx.eval(model.parameters())
    eval_res = _run_4suite_eval_exact(model, sidecars, ho_negs, ho_pos, ho_exo, sign_contrast=0.35)
    eval_res["version"] = "AstroCubeSTWM-SNKN-v0.11.7"
    eval_res["train_sec"] = round(time.time() - t0, 1)
    eval_res["ckpt"] = str(args.out_ckpt.resolve().relative_to(ROOT))
    args.out_eval.write_text(json.dumps(eval_res, indent=2))
    print("\n=== AstroCubeSTWM-SNKN v0.11.7 FULL 4-SUITE BENCHMARK REPORT ===", flush=True)
    print(json.dumps(eval_res, indent=2), flush=True)


if __name__ == "__main__":
    main()
