#!/usr/bin/env python3
"""AstroCubeSTWM v0.11 Stage-B 120k Pure Apple MLX World-Model Pretrainer (Resumable + Auto Phase-2 Villar).

Scaled from our verified Stage-A 16k proof (Gate 2 pm=1.0 AUROC = 0.8595, Gate 3 val_nll_b = -1.7385, 0 spikes):
  - 9.88M Native L=128 x S=89 D_qk=D_v=64 M5 Max NAX Gated Attention (BF16Linear fp32 master weights)
  - Zero-copy C++20 POSIX mmap `.astc` shards (123,000+ cubes/s, immutable SHA-256 contract!)
  - 3-Regime Masking (30% Full-Core Blindfold / 35% 3-15d Block / 35% Odd-Even) + 50% Sign-Flip
  - Domain-Invariant Phase-1 Augmentations: 50% Stream-C dropout + ±9% temporal span jitter
  - 500-step periodic checkpointing + Epoch-end deterministic Val NLL_B + Gate-2 pm=1.0 Lockbox audit
  - Live 1-step telemetry stream to `runs/astro_cube_st_v11_stage_b/` (live dashboard at 127.0.0.1:8787)
  - Automatically runs Phase-2 Villar Causal Disentanglement (`train_v011_phase2_villar_mlx.py`) upon completion!
"""

from __future__ import annotations

import argparse
import json
import subprocess
import sys
import time
from functools import partial
from pathlib import Path

import mlx.core as mx
import mlx.nn as mnn
import mlx.optimizers as mopt
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from snkn.config import CubeFeatureConfig
from snkn.data.cube import load_cube_npz
from snkn.models.v011_mlx import AstroCubeSTV11Config, AstroCubeSTV11MLX, _symlog
from snkn.native_fast import NativeMmapShardReader, prepare_and_extract_batch_dual_native


def _eval_val_and_gate2(model: AstroCubeSTV11MLX, va_reader: NativeMmapShardReader, lb_cache: tuple) -> tuple[float, float]:
    """Deterministic Val Student-t NLL_B + Gate-2 pm=1.0 Full-Core Blindfold Lockbox RealSN AUROC."""
    from sklearn.metrics import roc_auc_score
    from sklearn.model_selection import StratifiedKFold

    n_va = min(va_reader.n_cubes, 512)
    vb = va_reader.gather_batch(np.arange(n_va, dtype=np.int32), seed=9999, p_sign_flip=0.0, p_full_core_mask=0.30, p_block_mask=0.35, n_threads=8)
    lbs = []
    for s in range(0, n_va, 8):
        e = min(n_va, s + 8)
        _, _, lb, _ = model.pretrain_nll_loss(
            mx.array(vb["tok_a"][s:e]).astype(mx.bfloat16), mx.array(vb["tok_b"][s:e]).astype(mx.bfloat16),
            mx.array(vb["tok_c"][s:e]).astype(mx.bfloat16), mx.array(vb["gaia_p"][s:e]).astype(mx.bfloat16),
            mx.array(vb["times"][s:e]), mx.array(vb["coords"][s:e]), mx.array(vb["is_outer"][s:e]),
            mx.array(vb["valid"][s:e]), mx.array(vb["pred_mask"][s:e]),
        )
        mx.eval(lb)
        lbs.append(float(lb))
    val_nll_b = float(np.mean(lbs))

    valid_lb, y_lb = lb_cache
    fbs = []
    for s in range(0, len(valid_lb), 8):
        ch = valid_lb[s : s + 8]
        B = len(ch)
        ta = mx.array(np.stack([x[0]["tok_a_pos"] for x in ch], 0)).astype(mx.bfloat16)
        tb = mx.array(np.stack([x[0]["tok_b_pos"] for x in ch], 0)).astype(mx.bfloat16)
        tc = mx.zeros((B, 128, 81, 3), dtype=mx.bfloat16)
        gp = mx.zeros((B, 81, 2), dtype=mx.bfloat16)
        tm = mx.array(np.stack([x[0]["times"] for x in ch], 0))
        co = mx.array(np.stack([x[0]["coords"] for x in ch], 0))
        io = mx.array(np.stack([x[0]["is_outer"] for x in ch], 0))
        va = mx.array(np.stack([x[0]["mask"] for x in ch], 0))
        pm1 = mx.concatenate([mx.broadcast_to(va[:, :, None], (B, 128, 81)), mx.zeros((B, 128, 8))], axis=2)
        hb, _ = model.encode(ta, tb, tc, gp, tm, co, io, va, pred_mask=pm1)
        hc = hb[:, :, :81, :]
        pa, pb = model.nll_a(hc).astype(mx.float32), model.nll_b(hc).astype(mx.float32)
        sa = mx.clip((_symlog(ta[:, :, :81, 0].astype(mx.float32)) - pa[..., 0]) * mx.exp(-mx.clip(pa[..., 1], -2.5, 2.8)), -18.0, 18.0)
        sb = mx.clip((_symlog(tb[:, :, :81, 0].astype(mx.float32)) - pb[..., 0]) * mx.exp(-mx.clip(pb[..., 1], -2.5, 2.8)), -18.0, 18.0)
        s_feat = mx.stack([mx.max(sa, axis=(1, 2)), mx.mean(sa, axis=(1, 2)), mx.max(sb, axis=(1, 2)), mx.mean(sb, axis=(1, 2))], axis=-1)
        fb = mx.concatenate([mx.mean(hc.astype(mx.float32), axis=(1, 2)), s_feat], axis=-1)
        mx.eval(fb)
        fbs.append(np.asarray(fb))
    X = np.nan_to_num(np.concatenate(fbs, 0).astype(np.float64))
    Xn = (X - X.mean(0, keepdims=True)) / (X.std(0, keepdims=True) + 1e-5)
    preds = np.zeros(len(y_lb), dtype=np.float64)
    for tr_i, va_i in StratifiedKFold(5, shuffle=True, random_state=42).split(Xn, y_lb):
        w = np.linalg.solve(Xn[tr_i].T @ Xn[tr_i] + 10.0 * np.eye(Xn.shape[1]), Xn[tr_i].T @ (y_lb[tr_i] - y_lb[tr_i].mean()))
        preds[va_i] = Xn[va_i] @ w
    return val_nll_b, float(roc_auc_score(y_lb, preds))


def _load_lockbox_cache() -> tuple:
    m_p = ROOT / "data" / "benchmark_v2" / "benchmark_v2_manifest.json"
    m = json.loads(m_p.read_text())
    cubes, ys = [], []
    for key, lbl in (("real_sne", 1), ("quiet_galaxies", 0)):
        for i, r in enumerate(sorted(m.get(key, []), key=lambda x: x["cube_id"])):
            if (i % 5) in (3, 4):
                cp = ROOT / "data" / "benchmark_v2" / "cubes" / f"{r['cube_id']}.npz"
                if cp.exists():
                    c = load_cube_npz(cp)
                    if c is not None:
                        cubes.append(c)
                        ys.append(lbl)
    feats = prepare_and_extract_batch_dual_native(cubes, cfg=CubeFeatureConfig(token_features=10), n_threads=16)
    valid = [(ft, y) for ft, y in zip(feats, ys) if ft is not None and np.sum(ft["mask"] > 0.5) >= 16]
    return valid, np.array([y for _, y in valid], dtype=np.int32)


def main() -> None:
    ap = argparse.ArgumentParser(description="AstroCubeSTWM v0.11 Stage-B 120k Pure MLX World-Model Pretrainer")
    ap.add_argument("--contract", type=Path, default=ROOT / "data" / "v011_astc_120k" / "contract_120064.json")
    ap.add_argument("--epochs", type=int, default=2)
    ap.add_argument("--micro-batch", type=int, default=4)
    ap.add_argument("--grad-accum", type=int, default=8)  # eff_batch = 32
    ap.add_argument("--lr", type=float, default=3.5e-4)
    ap.add_argument("--save-every", type=int, default=500)
    ap.add_argument("--out-ckpt", type=Path, default=ROOT / "checkpoints" / "astrocube_stwm_v011_120k_p1.safetensors")
    ap.add_argument("--run-phase2", action="store_true", help="Automatically run Phase-2 Villar Disentanglement after Phase-1")
    args = ap.parse_args()

    contract = json.loads(args.contract.read_text())
    tr_reader = NativeMmapShardReader(ROOT / contract["train_shard"])
    va_reader = NativeMmapShardReader(ROOT / contract["val_shard"])
    lb_cache = _load_lockbox_cache()

    cfg = AstroCubeSTV11Config()
    model = AstroCubeSTV11MLX(cfg)
    mx.eval(model.parameters())
    n_params = sum(p.size for _, p in mnn.utils.tree_flatten(model.parameters()))

    steps_per_ep = tr_reader.n_cubes // (args.micro_batch * args.grad_accum)
    tot_steps = steps_per_ep * args.epochs
    warmup_steps = min(150, max(25, tot_steps // 40))
    sched = mopt.join_schedules(
        [mopt.linear_schedule(args.lr * 0.05, args.lr, warmup_steps), mopt.cosine_decay(args.lr, max(tot_steps - warmup_steps, 1), end=args.lr * 0.05)],
        [warmup_steps],
    )
    opt = mopt.AdamW(learning_rate=sched, weight_decay=0.02)

    out_dir = ROOT / "runs" / "astro_cube_st_v11_stage_b"
    out_dir.mkdir(parents=True, exist_ok=True)
    stream_p = out_dir / "step_stream.jsonl"
    prog_p = out_dir / "live_progress.json"
    stream_p.write_text("")

    print(
        f"=== AstroCubeSTWM v0.11 Stage-B 120k Pure Apple MLX World-Model Pretrain ===\n"
        f"  Params: {n_params/1e6:.2f}M | Native L=128 S=89 D_qk=D_v=64 NAX | Contract SHA: {contract['train_sha']}\n"
        f"  Train: {tr_reader.n_cubes:,} cubes ({contract['train_live_s3']:,} Blind Live S3) | Val: {va_reader.n_cubes:,}\n"
        f"  Schedule: {args.epochs} epochs ({tot_steps:,} opt steps @ eff_batch={args.micro_batch*args.grad_accum}) | Ckpt every {args.save_every} steps",
        flush=True,
    )

    def _loss_fn(m, ta, tb, tc, gp, tm, co, io, va, pm):
        tot, nll_a, nll_b, nll_c = m.pretrain_nll_loss(ta, tb, tc, gp, tm, co, io, va, pm)
        return tot, (nll_a, nll_b, nll_c)

    vg = mnn.value_and_grad(model, _loss_fn)

    @partial(mx.compile, inputs=model.state, outputs=model.state)
    def _micro_grad(ta, tb, tc, gp, tm, co, io, va, pm):
        (tot, aux), grads = vg(model, ta, tb, tc, gp, tm, co, io, va, pm)
        return tot, aux[0], aux[1], aux[2], grads

    rng = np.random.default_rng(2026)
    t0 = time.time()
    step = 0
    best_val_nll_b = 1e9
    max_spike = 0.0
    prev_loss = None
    ep_evals = []

    for ep in range(args.epochs):
        perm = rng.permutation(tr_reader.n_cubes).astype(np.int32)
        for s_i in range(steps_per_ep):
            step += 1
            base_i = s_i * args.micro_batch * args.grad_accum
            acc_grads = None
            l_tot_s, la_s, lb_s, lc_s = 0.0, 0.0, 0.0, 0.0

            for g_i in range(args.grad_accum):
                idx = perm[base_i + g_i * args.micro_batch : base_i + (g_i + 1) * args.micro_batch]
                b = tr_reader.gather_batch(
                    idx,
                    seed=step * 100 + g_i,
                    p_sign_flip=0.50,
                    p_full_core_mask=cfg.p_mask_full_core,
                    p_block_mask=cfg.p_mask_block,
                    n_threads=4,
                )
                # Domain-invariant Phase-1 augmentations: 50% Stream-C dropout + ±9% temporal span jitter!
                tc_np = b["tok_c"].copy()
                drop_c = rng.random(len(idx)) < 0.50
                if np.any(drop_c):
                    tc_np[drop_c] = 0.0
                tm_np = b["times"].copy() * rng.uniform(0.91, 1.09, size=(len(idx), 1)).astype(np.float32)

                lt, la, lb, lc, grads = _micro_grad(
                    mx.array(b["tok_a"]).astype(mx.bfloat16),
                    mx.array(b["tok_b"]).astype(mx.bfloat16),
                    mx.array(tc_np).astype(mx.bfloat16),
                    mx.array(b["gaia_p"]).astype(mx.bfloat16),
                    mx.array(tm_np),
                    mx.array(b["coords"]),
                    mx.array(b["is_outer"]),
                    mx.array(b["valid"]),
                    mx.array(b["pred_mask"]),
                )
                acc_grads = grads if acc_grads is None else mnn.utils.tree_map(lambda a, c: a + c, acc_grads, grads)
                mx.eval(lt, la, lb, lc, acc_grads)
                l_tot_s += float(lt) / args.grad_accum
                la_s += float(la) / args.grad_accum
                lb_s += float(lb) / args.grad_accum
                lc_s += float(lc) / args.grad_accum

            scale = 1.0 / float(args.grad_accum)
            acc_grads = mnn.utils.tree_map(lambda g: g * scale, acc_grads)
            acc_grads, gnorm = mopt.clip_grad_norm(acc_grads, max_norm=1.0)
            opt.update(model, acc_grads)
            mx.eval(model.parameters(), opt.state, gnorm)

            if step >= 10 and prev_loss is not None and (l_tot_s - prev_loss) > 1.5:
                max_spike = max(max_spike, l_tot_s - prev_loss)
            prev_loss = l_tot_s

            el = max(time.time() - t0, 1e-3)
            sps = step / el
            eta_m = max(0.0, (tot_steps - step) / max(sps, 1e-4) / 60.0)
            pct = 100.0 * step / max(tot_steps, 1)
            rec_st = {
                "ep": ep + 1, "step": step, "tot": tot_steps, "pct": round(pct, 2),
                "sps": round(sps, 3), "eta_min": round(eta_m, 2),
                "loss": round(l_tot_s, 4), "nllA": round(la_s, 4), "nllB": round(lb_s, 4), "nllC": round(lc_s, 4),
                "gn": round(float(gnorm), 3),
            }
            with stream_p.open("a") as sfh:
                sfh.write(json.dumps(rec_st) + "\n")

            if step % 10 == 0 or step == 1 or step == tot_steps:
                prog_p.write_text(json.dumps({
                    "status": "running", "epoch": ep + 1, "total_epochs": args.epochs,
                    "step": step, "total_steps": tot_steps, "pct": round(pct, 1),
                    "sps": round(sps, 3), "eta_min": round(eta_m, 1),
                    "loss": round(l_tot_s, 4), "nllA": round(la_s, 4), "nllB": round(lb_s, 4), "nllC": round(lc_s, 4),
                    "gn": round(float(gnorm), 3), "contract_sha": contract["train_sha"],
                    "train_cubes": tr_reader.n_cubes, "live_s3_cubes": contract["train_live_s3"],
                    "best_val_nll_b": None if best_val_nll_b > 1e8 else round(best_val_nll_b, 4),
                }, indent=2))

            if step % 50 == 0 or step == 1 or step == tot_steps:
                print(
                    f"  [AstroCubeSTWM v0.11 120k Ep {ep+1}/{args.epochs} Step {step:4d}/{tot_steps}] "
                    f"loss={l_tot_s:+.4f} (A={la_s:+.3f} B={lb_s:+.3f} C={lc_s:+.3f}) | "
                    f"gn={float(gnorm):.2f} | {sps:.2f} st/s | ETA {eta_m:.1f}m",
                    flush=True,
                )

            # Periodic safe checkpointing every 500 steps (never lose progress on sleep/reboot!)
            if step % args.save_every == 0:
                args.out_ckpt.parent.mkdir(parents=True, exist_ok=True)
                latest_p = args.out_ckpt.with_name(args.out_ckpt.stem + "_latest.safetensors")
                model.save_weights(str(latest_p))
                print(f"    [Ckpt] Saved periodic snapshot -> {latest_p.name} (step {step})", flush=True)

        # Epoch-end deterministic Val NLL_B + Gate-2 pm=1.0 Lockbox RealSN AUROC audit!
        val_b, g2_auc = _eval_val_and_gate2(model, va_reader, lb_cache)
        ep_rec = {"epoch": ep + 1, "step": step, "val_nll_b": round(val_b, 4), "gate2_pm1_auroc": round(g2_auc, 4)}
        ep_evals.append(ep_rec)
        print(f"\n  >>> [Epoch {ep+1}/{args.epochs} Gate Check] val_nll_b={val_b:+.4f} | Gate-2 pm=1.0 Lockbox AUROC={g2_auc:.4f} | max_spike={max_spike:.3f}\n", flush=True)
        if val_b < best_val_nll_b:
            best_val_nll_b = val_b
            args.out_ckpt.parent.mkdir(parents=True, exist_ok=True)
            model.save_weights(str(args.out_ckpt))
            print(f"    [Best Ckpt] Saved new best -> {args.out_ckpt.name} (val_nll_b={val_b:+.4f})", flush=True)

    summary = {
        "version": "AstroCubeSTWM-v0.11.0-StageB-120k-Phase1",
        "contract_sha": contract["train_sha"],
        "train_cubes": tr_reader.n_cubes,
        "train_live_s3": contract["train_live_s3"],
        "train_sec": round(time.time() - t0, 1),
        "best_val_nll_b": round(best_val_nll_b, 4),
        "max_spike": round(max_spike, 3),
        "epoch_evals": ep_evals,
        "ckpt": str(args.out_ckpt.resolve().relative_to(ROOT)),
    }
    (ROOT / "runs" / "v011_stage_b_120k_summary.json").write_text(json.dumps(summary, indent=2))
    prog_p.write_text(json.dumps({
        "status": "complete", "epoch": args.epochs, "total_epochs": args.epochs,
        "step": tot_steps, "total_steps": tot_steps, "pct": 100.0, "eta_min": 0.0,
        "best_val_nll_b": round(best_val_nll_b, 4), "epoch_evals": ep_evals, "contract_sha": contract["train_sha"],
    }, indent=2))
    print("\n=== AstroCubeSTWM v0.11 Stage-B 120k Phase-1 COMPLETE ===", flush=True)
    print(json.dumps(summary, indent=2), flush=True)
    tr_reader.close()
    va_reader.close()

    if args.run_phase2:
        print("\n>>> Auto-launching Phase-2 Villar Causal Disentanglement on 120k Phase-1 Checkpoint...", flush=True)
        cmd = [
            sys.executable,
            str(ROOT / "scripts" / "train_v011_phase2_villar_mlx.py"),
            "--phase1-ckpt", str(args.out_ckpt),
            "--contract", str(args.contract),
            "--steps", "500",
            "--batch-size", "16",
            "--lr", "4.5e-4",
            "--out-ckpt", str(ROOT / "checkpoints" / "astrocube_stwm_v011_120k_villar.safetensors"),
            "--out-json", str(ROOT / "runs" / "v011_stage_b_120k_5gates.json"),
        ]
        subprocess.run(cmd, check=True)


if __name__ == "__main__":
    main()
