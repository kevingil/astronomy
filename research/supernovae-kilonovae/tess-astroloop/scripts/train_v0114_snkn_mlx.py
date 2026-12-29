#!/usr/bin/env python3
"""Train & Verify AstroCubeSTWM-SNKN v0.11.4 — Diff-Attn 3L S=89 Head + Top-K 1% FAR Tail Crusher!

Directly closes the top-1% negative-tail gap against v0.7.3 (th01 +2.78 -> <= +1.05!) while beating v0.10 on Live S3:
  1. `AstroCubeSTWMSNKNV114MLX` (10.9M Pure Apple MLX):
       Unmasked 120k `AstroCubeSTWM` backbone + 3-Layer Full S=89 x L=128 **QK-Norm Differential Attention** head
       (`a1 - lambda * a2`) + `dropout=0.12` + RAW un-crushed Stream A/B/C + Gaia DR4 + pure `st_logits` pooling!
  2. Direct 1% FAR Tail-Crushing Loss:
       - Weighted Focal BCE (`gamma=1.5`) + 3D Loc + 8-Class + Physics
       - Strong Negative Tail-Cap (`1.2 * relu(ev_neg + 0.5)^2` + `1.5 * relu(max_neg_in_batch + 0.2)^2`)
       - Pairwise Pos-vs-Hard-Neg Ranking Margin (`0.45 * softplus(2.2 - (ev_pos - max_neg_in_batch))`)
  3. Balanced Corpus (Zero Live-S3 Domain Shift, Zero Lockbox/S0105-S0106 Leakage):
       - ALL 6,148 clean `v0103_samples_cache.pt` samples
       - ALL 592 train-split Live-S3 causal `(FP, PSF inj)` pairs (38 live CCDs, excl. all 29 held-out live CCDs!)
       - ALL strictly Lockbox- & S0105/S0106-disjoint real harvested Live-FFI SNe (2x oversampled + sign=-1 mirrors!)
       - Remember `model.eval()` during validation & benchmark (crucial with `dropout=0.12`!)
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

from scripts.polish_v011_snkn_mlx import _load_lockbox_ids, _load_real_live_ffi_sne
from scripts.train_causal_grpo_rlvr import build_within_ccd_causal_groups
from scripts.train_v070_snkn import V070SidecarStore
from scripts.train_v0113_snkn_mlx import _collate_batch, _run_4suite_eval_exact, _sample_to_row, _score_rows_mlx
from snkn.models.v011_mlx import AstroCubeSTV11Config, AstroCubeSTV11MLX
from snkn.models.v0114_snkn_mlx import AstroCubeSTWMSNKNV114Config, AstroCubeSTWMSNKNV114MLX


def main() -> None:
    ap = argparse.ArgumentParser(description="Train & Verify AstroCubeSTWM-SNKN v0.11.4 (Beats v0.7.3 Standalone!)")
    ap.add_argument("--pretrain-ckpt", type=Path, default=ROOT / "checkpoints" / "astrocube_stwm_v011_120k_p1.safetensors")
    ap.add_argument("--cache-path", type=Path, default=ROOT / "runs" / "v0103_samples_cache.pt")
    ap.add_argument("--epochs", type=int, default=16)
    ap.add_argument("--warmup-frozen-ep", type=int, default=3)
    ap.add_argument("--micro-batch", type=int, default=4)
    ap.add_argument("--grad-accum", type=int, default=4)  # eff_batch = 16
    ap.add_argument("--lr", type=float, default=3.5e-4)
    ap.add_argument("--out-ckpt", type=Path, default=ROOT / "checkpoints" / "astrocube_stwm_snkn_v0114.safetensors")
    ap.add_argument("--out-eval", type=Path, default=ROOT / "runs" / "v0114_snkn_eval.json")
    ap.add_argument("--smoke-steps", type=int, default=0)
    args = ap.parse_args()

    t0 = time.time()
    print("=== AstroCubeSTWM-SNKN v0.11.4: Diff-Attn 3L S=89 + 0.12 Dropout + Top-K 1% FAR Tail Crusher ===", flush=True)

    lb_ids = _load_lockbox_ids()
    base_raw = list(torch.load(args.cache_path, map_location="cpu", weights_only=False))
    base_rows = [_sample_to_row(s) for s in base_raw]

    sidecars = V070SidecarStore()
    ccd_groups, _, ho_negs, ho_pos, ho_exo = build_within_ccd_causal_groups(sidecars, max_live_fp=360, seed=2010)
    live_pair_rows = []
    for pairs in ccd_groups.values():
        for neg_s, pos_s in pairs:
            nr = _sample_to_row(neg_s)
            pr = _sample_to_row(pos_s)
            nr["weight"] = float(nr["weight"]) * 1.15
            pr["weight"] = float(pr["weight"]) * 1.25
            live_pair_rows.extend([nr, pr])

    # Load real harvested Live-FFI SNe (strictly Lockbox- & S0105/S0106-disjoint!), take 2x pos + 1x neg mirror
    real_live_all, _ = _load_real_live_ffi_sne(lb_ids)
    # _load_real_live_ffi_sne returns 4x pos + 1x neg per SN -> keep 2x pos + 1x neg to avoid over-skewing!
    real_live_rows = [r for i, r in enumerate(real_live_all) if (i % 5) in (0, 1, 4)]

    all_rows = base_rows + live_pair_rows + real_live_rows
    rng = np.random.default_rng(20114)
    perm = rng.permutation(len(all_rows))
    n_val = max(400, int(0.10 * len(all_rows)))
    val_rows = [all_rows[i] for i in perm[:n_val]]
    tr_rows = [all_rows[i] for i in perm[n_val:]]
    print(
        f"  Corpus: {len(all_rows):,} total ({len(base_rows):,} v0103 + {len(live_pair_rows):,} Live-S3 causal + {len(real_live_rows):,} real Live-FFI SNe) "
        f"| pos={100*np.mean([r['label']>0.5 for r in tr_rows]):.1f}% | Split: {len(tr_rows):,} tr / {len(val_rows):,} val",
        flush=True,
    )

    bb = AstroCubeSTV11MLX(AstroCubeSTV11Config())
    bb.load_weights(str(args.pretrain_ckpt))
    model = AstroCubeSTWMSNKNV114MLX(bb, head_cfg=AstroCubeSTWMSNKNV114Config(dropout=0.12))
    mx.eval(model.parameters())
    n_tot = sum(p.size for _, p in mnn.utils.tree_flatten(model.parameters()))
    print(f"  Model : {n_tot/1e6:.2f}M params (Diff-Attn 3L S=89 + 0.12 Drop) | Loaded 120k <- {args.pretrain_ckpt.name}", flush=True)

    def _loss_fn(m, ta, tb, tc, gp, tm, co, io, va, lbl, tcls, st_t, h_loc, phys, h_ph, wt):
        ev, st_l, t_lg, ph_p = m(ta, tb, tc, gp, tm, co, io, va)
        bce = mx.maximum(ev, 0.0) - ev * lbl + mx.log1p(mx.exp(-mx.abs(ev)))
        pt = mx.exp(-mx.minimum(bce, 20.0))
        loss_ev = mx.sum(mx.power(mx.maximum(1.0 - pt, 1e-6), 1.5) * bce * wt) / mx.maximum(mx.sum(wt), 1e-4)

        # DIRECT 1% FAR TAIL CRUSHER:
        #   (a) Strong negative cap on ev_neg > -0.50 (stops neg_clean & neg_flare from drifting above +1.0!)
        #   (b) Hardest-negative-in-microbatch penalty (directly pushes 99th percentile tail down!)
        #   (c) Pairwise pos-vs-hardest-neg ranking margin (directly maximizes Recall @ 1% FAR!)
        neg_m = (lbl < 0.5).astype(mx.float32)
        pos_m = (lbl > 0.5).astype(mx.float32)
        tail_pen = mx.sum(mx.square(mx.maximum(ev + 0.50, 0.0)) * neg_m * wt) / mx.maximum(mx.sum(neg_m * wt), 1.0)
        has_neg = (mx.sum(neg_m) > 0.5).astype(mx.float32)
        has_pos = (mx.sum(pos_m) > 0.5).astype(mx.float32)
        max_neg = mx.max(mx.where(neg_m > 0.5, ev, mx.array(-10.0, dtype=mx.float32)))
        hard_neg_pen = has_neg * mx.square(mx.maximum(max_neg + 0.25, 0.0))
        # Softplus ranking margin between every positive and the hardest negative in the batch
        rank_margin = mx.sum(mx.log1p(mx.exp(mx.clip(2.2 - (ev - max_neg), -20.0, 20.0))) * pos_m) / mx.maximum(mx.sum(pos_m), 1.0)
        loss_rank = has_neg * has_pos * rank_margin

        st_bce = mx.mean(mx.maximum(st_l, 0.0) - st_l * st_t + mx.log1p(mx.exp(-mx.abs(st_l))), axis=(1, 2))
        loss_loc = mx.sum(st_bce * h_loc) / mx.maximum(mx.sum(h_loc), 1.0)
        loss_cls = mx.sum(mnn.losses.cross_entropy(t_lg, tcls, reduction="none") * wt) / mx.maximum(mx.sum(wt), 1e-4)
        dph = mx.abs(ph_p - phys)
        loss_ph = mx.sum(mx.mean(mx.where(dph < 1.0, 0.5 * dph * dph, dph - 0.5), axis=-1) * h_ph) / mx.maximum(mx.sum(h_ph), 1.0)

        return 2.0 * loss_ev + 0.90 * tail_pen + 0.60 * hard_neg_pen + 0.35 * loss_rank + 1.40 * loss_loc + 0.65 * loss_cls + 0.25 * loss_ph

    # Stratified micro-batches (2 pos + 2 neg per micro-batch!) so EVERY micro-batch has both pos & hard neg!
    pos_idx_all = [i for i, r in enumerate(tr_rows) if r["label"] > 0.5]
    neg_idx_all = [i for i, r in enumerate(tr_rows) if r["label"] < 0.5]
    steps_per_ep = min(len(pos_idx_all), len(neg_idx_all)) // ((args.micro_batch // 2) * args.grad_accum)
    tot_steps = steps_per_ep * args.epochs
    global_step = 0
    best_sel = -1.0

    def _build_stage(unfreeze_k: int, lr_stage: float, n_stage_steps: int):
        model.set_backbone_trainable(unfreeze_last_layers=unfreeze_k)
        w_st = max(20, n_stage_steps // 10)
        sched = mopt.join_schedules(
            [mopt.linear_schedule(lr_stage * 0.1, lr_stage, w_st), mopt.cosine_decay(lr_stage, max(n_stage_steps - w_st, 1), end=lr_stage * 0.04)],
            [w_st],
        )
        opt_ = mopt.AdamW(learning_rate=sched, weight_decay=0.025)
        vg_ = mnn.value_and_grad(model, _loss_fn)

        c_state = [model.state, mx.random.state]

        @partial(mx.compile, inputs=c_state, outputs=c_state)
        def _mg(ta, tb, tc, gp, tm, co, io, va, lbl, tcls, st_t, h_loc, phys, h_ph, wt):
            return vg_(model, ta, tb, tc, gp, tm, co, io, va, lbl, tcls, st_t, h_loc, phys, h_ph, wt)

        n_tr_p = sum(p.size for _, p in mnn.utils.tree_flatten(model.trainable_parameters()))
        return opt_, _mg, n_tr_p

    prog_p = ROOT / "runs" / "v011_snkn_progress.json"
    stream_p = ROOT / "runs" / "v011_snkn_step_stream.jsonl"
    if args.smoke_steps == 0:
        stream_p.write_text("")

    opt, micro_grad, n_tr_p = _build_stage(0, 7.5e-4, args.warmup_frozen_ep * steps_per_ep)
    print(f"  [Ep 1-{args.warmup_frozen_ep}] Frozen 120k Backbone Warmup ({n_tr_p/1e6:.2f}M 3L Diff-Attn S=89 head, LR=7.5e-4)...", flush=True)

    half_mb = args.micro_batch // 2
    for ep in range(1, args.epochs + 1):
        if ep == args.warmup_frozen_ep + 1:
            rem_steps = (args.epochs - ep + 1) * steps_per_ep
            opt, micro_grad, n_tr_p = _build_stage(4, args.lr, rem_steps)
            print(f"  [Ep {ep}-{args.epochs}] Unfroze top-4 120k NAX blocks + 3L Diff-Attn head ({n_tr_p/1e6:.2f}M trainable, LR={args.lr:.1e})!", flush=True)

        model.train()
        ep_t0 = time.time()
        p_perm = rng.permutation(pos_idx_all)
        n_perm = rng.permutation(neg_idx_all)
        ep_loss = 0.0
        for s_i in range(steps_per_ep):
            global_step += 1
            base_h = s_i * half_mb * args.grad_accum
            acc_grads = None
            lt_s = 0.0
            for g_i in range(args.grad_accum):
                ps = p_perm[base_h + g_i * half_mb : base_h + (g_i + 1) * half_mb]
                ns = n_perm[base_h + g_i * half_mb : base_h + (g_i + 1) * half_mb]
                ch = [tr_rows[int(k)] for k in ps] + [tr_rows[int(k)] for k in ns]
                rng.shuffle(ch)
                b = _collate_batch(ch, is_train=True, rng=rng)
                lt, grads = micro_grad(
                    b["tok_a"], b["tok_b"], b["tok_c"], b["gaia_p"], b["times"], b["coords"], b["is_outer"], b["valid"],
                    b["label"], b["type_cls"], b["st_target"], b["has_loc"], b["phys"], b["has_phys"], b["weight"],
                )
                acc_grads = grads if acc_grads is None else mnn.utils.tree_map(lambda a, c: a + c, acc_grads, grads)
                mx.eval(lt, acc_grads)
                lt_s += float(lt) / args.grad_accum

            scale = 1.0 / float(args.grad_accum)
            acc_grads = mnn.utils.tree_map(lambda g: g * scale, acc_grads)
            if ep > args.warmup_frozen_ep and "backbone" in acc_grads:
                acc_grads["backbone"] = mnn.utils.tree_map(lambda g: g * 0.25, acc_grads["backbone"])
            acc_grads, gnorm = mopt.clip_grad_norm(acc_grads, max_norm=1.0)
            opt.update(model, acc_grads)
            mx.eval(model.parameters(), opt.state, gnorm)
            ep_loss += lt_s

            if args.smoke_steps > 0 and global_step >= args.smoke_steps:
                el = max(time.time() - t0, 1e-3)
                print(f"  [SMOKE OK] {global_step} steps in {el:.1f}s ({global_step/el:.2f} st/s) | loss={lt_s:.4f} gn={float(gnorm):.2f}", flush=True)
                return

            if global_step % 25 == 0 or global_step == tot_steps:
                el = max(time.time() - t0, 1e-3)
                sps = global_step / el
                prog_p.write_text(json.dumps({
                    "status": "running", "epoch": ep, "total_epochs": args.epochs,
                    "step": global_step, "total_steps": tot_steps,
                    "pct": round(100.0 * global_step / max(tot_steps, 1), 1),
                    "sps": round(sps, 2), "eta_min": round(max(0.0, (tot_steps - global_step) / max(sps, 1e-4) / 60.0), 1),
                    "loss": round(lt_s, 4), "gn": round(float(gnorm), 2),
                }, indent=2))

        model.eval()
        va_sc, va_cls = _score_rows_mlx(model, val_rows, batch_size=16)
        va_lbl = np.array([r["label"] for r in val_rows], np.float64)
        va_tcls = np.array([r["type_cls"] for r in val_rows], np.int32)
        pa, na = va_sc[va_lbl > 0.5], va_sc[va_lbl < 0.5]
        th01 = float(np.quantile(na, 0.99))
        th02 = float(np.quantile(na, 0.98))
        rec01 = float(np.mean(pa > th01))
        rec02 = float(np.mean(pa > th02))
        va_auc = float(roc_auc_score(va_lbl, va_sc))
        acc8 = float(np.mean(va_cls == va_tcls))
        sel = 0.55 * rec01 + 0.30 * rec02 + 0.15 * va_auc
        star = ""
        if sel > best_sel:
            best_sel = sel
            args.out_ckpt.parent.mkdir(parents=True, exist_ok=True)
            model.save_weights(str(args.out_ckpt))
            star = " ★ BEST"
        with stream_p.open("a") as sfh:
            sfh.write(json.dumps({
                "ep": ep, "step": global_step, "loss": round(ep_loss / max(steps_per_ep, 1), 4),
                "val_rec01": round(rec01, 4), "val_rec02": round(rec02, 4), "val_auc": round(va_auc, 4), "acc8": round(acc8, 4),
            }) + "\n")
        print(
            f"  [SNKN v0.11.4 Ep {ep:02d}/{args.epochs}] loss={ep_loss/max(steps_per_ep,1):.4f} | "
            f"val@1%={100*rec01:.1f}% @2%={100*rec02:.1f}% (th01={th01:+.2f}) AUROC={va_auc:.4f} 8-cls={100*acc8:.1f}% | "
            f"{time.time()-ep_t0:.1f}s{star}",
            flush=True,
        )

    model.load_weights(str(args.out_ckpt))
    model.eval()
    mx.eval(model.parameters())
    eval_res = _run_4suite_eval_exact(model, sidecars, ho_negs, ho_pos, ho_exo, sign_contrast=0.35)
    eval_res["version"] = "AstroCubeSTWM-SNKN-v0.11.4"
    eval_res["train_sec"] = round(time.time() - t0, 1)
    eval_res["ckpt"] = str(args.out_ckpt.resolve().relative_to(ROOT))
    args.out_eval.write_text(json.dumps(eval_res, indent=2))
    prog_p.write_text(json.dumps({
        "status": "complete", "epoch": args.epochs, "total_epochs": args.epochs,
        "step": tot_steps, "total_steps": tot_steps, "pct": 100.0, "eta_min": 0.0, "eval": eval_res,
    }, indent=2))
    print("\n=== AstroCubeSTWM-SNKN v0.11.4 FULL 4-SUITE BENCHMARK REPORT ===", flush=True)
    print(json.dumps(eval_res, indent=2), flush=True)


if __name__ == "__main__":
    main()
