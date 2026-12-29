#!/usr/bin/env python3
"""AstroCubeST v0.11.0 Pure Apple MLX Stage-A 16k Diagnostic Gate & Pretrainer.

Fail-Early Protocol (zero wasted 120k hours!):
  - Trains AstroCubeSTV11MLX (9.87M, native L=128 x S=89, D_qk=D_v=64 NAX Gated Attention, bf16)
    directly from zero-copy C++20 POSIX mmap `.astc` shards (123k cubes/s!).
  - Uses 30% 100%-full-core blindfold masking + 35% contiguous 3-15d block + 35% Odd/Even masking
    so the backbone learns BOTH counterfactual core prediction AND full unblindfolded morphology!
  - Uses B=4 microbatches (M5 Max cache sweet spot) + compiled gradient accumulation (eff_batch=32),
    CosineLR, AdamW, and grad-norm clipping <= 1.0 (zero mx.checkpoint recompute overhead!).
  - Evaluates ALL 5 Mandatory Stage-A Gates at completion and saves `runs/v011_stage_a_gates.json`:
      Gate 1: Representation eRank >= 50 / 256
      Gate 2: Full-Core Blindfold (pm_core=1.0) Lockbox RealSN Linear Probe AUROC >= 0.75
      Gate 3: Val Student-t NLL_B < -1.50 AND max_spike == 0
      Gate 4: Unblindfolded Lockbox RealSN Linear Probe AUROC > 0.834 (beats v0.10.0 Stage-A!)
      Gate 5: TESSCut vs Live AWS-S3 Domain Probe Accuracy < 0.70 (unified C++20 CPM!)
"""

from __future__ import annotations

from functools import partial
import argparse
import json
import math
import sys
import time
from pathlib import Path

import mlx.core as mx
import mlx.nn as mnn
import mlx.optimizers as mopt
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from snkn.config import CubeFeatureConfig
from snkn.data.cube import load_cube_npz
from snkn.models.v011_mlx import AstroCubeSTV11Config, AstroCubeSTV11MLX
from snkn.native_fast import NativeMmapShardReader, prepare_and_extract_batch_dual_native


def _harmonize_eval_ab(tok_a: np.ndarray, tok_b: np.ndarray, valid: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Match pack_v011_astc_shards.py v0.11.1 per-cube robust MAD harmonization on eval cubes."""
    ok = valid > 0.5
    if int(np.sum(ok)) < 16:
        return tok_a, tok_b
    ta = tok_a.astype(np.float32, copy=True)
    tb = tok_b.astype(np.float32, copy=True)
    ma = float(np.median(np.abs(ta[ok, :81, 0]))) * 1.4826
    mb = float(np.median(np.abs(tb[ok, :, 0]))) * 1.4826
    if ma > 0.05:
        ta[..., 0] = np.clip(ta[..., 0] / float(np.clip(ma, 0.5, 2.5)), -25.0, 25.0)
    if mb > 0.05:
        sb = float(np.clip(mb, 0.5, 4.0))
        tb[..., 0] = np.clip(tb[..., 0] / sb, -25.0, 25.0)
        tb[..., 1] = np.clip(tb[..., 1] / sb, -25.0, 25.0)
        tb[..., 2] = np.clip(tb[..., 2] / max(float(np.median(np.abs(tb[ok, :, 2])) * 1.4826), 0.15), -10.0, 10.0)
    u_med = float(np.median(np.abs(ta[ok, :81, 2])))
    if u_med > 1e-3:
        ta[..., 2] = np.clip(ta[..., 2] / u_med * 0.15, -5.0, 5.0)
    for ch in (7, 8):
        c_mad = float(np.median(np.abs(ta[ok, :81, ch]))) * 1.4826
        if c_mad > 1e-3:
            ta[..., ch] = np.clip(ta[..., ch] / c_mad * 0.10, -5.0, 5.0)
    return ta, tb


def _compute_erank_np(Z: np.ndarray) -> float:
    zc = Z.astype(np.float64) - Z.mean(axis=0, keepdims=True)
    s = np.linalg.svd(zc, compute_uv=False)
    p = (s * s) / max(float(np.sum(s * s)), 1e-12)
    p = np.clip(p, 1e-12, 1.0)
    return float(np.exp(-np.sum(p * np.log(p))))


def _ridge_probe_auroc(X: np.ndarray, y: np.ndarray, reg: float = 10.0) -> float:
    """5-fold stratified Ridge linear probe AUROC (fast, deterministic, zero-overfit diagnostic)."""
    from sklearn.metrics import roc_auc_score
    from sklearn.model_selection import StratifiedKFold

    X = np.nan_to_num(X.astype(np.float64), nan=0.0, posinf=0.0, neginf=0.0)
    mu = X.mean(axis=0, keepdims=True)
    sd = X.std(axis=0, keepdims=True) + 1e-5
    Xn = (X - mu) / sd

    preds = np.zeros(len(y), dtype=np.float64)
    skf = StratifiedKFold(n_splits=5, shuffle=True, random_state=42)
    for tr, va in skf.split(Xn, y):
        Xtr, ytr = Xn[tr], y[tr].astype(np.float64)
        D = Xtr.shape[1]
        A = Xtr.T @ Xtr + reg * np.eye(D)
        w = np.linalg.solve(A, Xtr.T @ (ytr - ytr.mean()))
        preds[va] = Xn[va] @ w
    return float(roc_auc_score(y, preds))


def _evaluate_5_gates(
    model: AstroCubeSTV11MLX,
    val_reader: NativeMmapShardReader,
    val_domains: np.ndarray,
    val_nll_b: float,
    max_spike: float,
) -> dict:
    """Run all 5 Stage-A Diagnostic Gates (eRank, pm=1.0 blindfold probe, unblindfolded probe, domain probe)."""
    t0 = time.time()
    n_val = min(val_reader.n_cubes, 512)
    idx_v = np.arange(n_val, dtype=np.int32)
    vb = val_reader.gather_batch(idx_v, seed=4242, p_sign_flip=0.0, p_full_core_mask=0.0, p_block_mask=0.0, n_threads=8)

    # Extract pooled validation representations on PURE physics subspace h_phys (192d) for Gate 1 (eRank) & Gate 5 (Domain invariance)
    dp = model.cfg.d_phys
    feats_val = []
    bs = 8
    for s in range(0, n_val, bs):
        e = min(n_val, s + bs)
        h_fin, key_ok = model.encode(
            mx.array(vb["tok_a"][s:e]).astype(mx.bfloat16),
            mx.array(vb["tok_b"][s:e]).astype(mx.bfloat16),
            mx.array(vb["tok_c"][s:e]).astype(mx.bfloat16),
            mx.array(vb["gaia_p"][s:e]).astype(mx.bfloat16),
            mx.array(vb["times"][s:e]),
            mx.array(vb["coords"][s:e]),
            mx.array(vb["is_outer"][s:e]),
            mx.array(vb["valid"][s:e]),
            pred_mask=None,
        )
        z_p, _ = model.pool_cube_villar(h_fin, key_ok)
        mx.eval(z_p)
        feats_val.append(np.asarray(z_p))
    Z_val = np.concatenate(feats_val, axis=0)
    erank = _compute_erank_np(Z_val)
    dom_y = val_domains[:n_val]
    dom_auc = _ridge_probe_auroc(Z_val, dom_y) if len(np.unique(dom_y)) == 2 else 0.50

    # Gate 2 (pm_core=1.0 blindfold!) & Gate 4 (unblindfolded) on Sealed Lockbox Real SNe vs Quiet Galaxies!
    m_p = ROOT / "data" / "benchmark_v2" / "benchmark_v2_manifest.json"
    lb_cubes, lb_y = [], []
    if m_p.exists():
        m = json.loads(m_p.read_text())
        for key, lbl in (("real_sne", 1), ("quiet_galaxies", 0)):
            recs = sorted(m.get(key, []), key=lambda r: r["cube_id"])
            for i, r in enumerate(recs):
                if (i % 5) in (3, 4):  # 40% Sealed Lockbox
                    cp = ROOT / "data" / "benchmark_v2" / "cubes" / f"{r['cube_id']}.npz"
                    if cp.exists():
                        c = load_cube_npz(cp)
                        if c is not None:
                            lb_cubes.append(c)
                            lb_y.append(lbl)
    lb_feats = prepare_and_extract_batch_dual_native(lb_cubes, cfg=CubeFeatureConfig(token_features=10), n_threads=16)
    valid_lb = [(ft, y) for ft, y in zip(lb_feats, lb_y) if ft is not None and np.sum(ft["mask"] > 0.5) >= 16]
    y_lb = np.array([y for _, y in valid_lb], dtype=np.int32)

    z_unb_list, z_pm1_list = [], []
    for s in range(0, len(valid_lb), bs):
        ch = valid_lb[s : s + bs]
        B = len(ch)
        h_ab = [_harmonize_eval_ab(x[0]["tok_a_pos"], x[0]["tok_b_pos"], x[0]["mask"]) for x in ch]
        ta = mx.array(np.stack([p[0] for p in h_ab], axis=0)).astype(mx.bfloat16)
        tb = mx.array(np.stack([p[1] for p in h_ab], axis=0)).astype(mx.bfloat16)
        tc = mx.zeros((B, 128, 81, 3), dtype=mx.bfloat16)
        gp = mx.zeros((B, 81, 2), dtype=mx.bfloat16)
        tm = mx.array(np.stack([x[0]["times"] for x in ch], axis=0))
        co = mx.array(np.stack([x[0]["coords"] for x in ch], axis=0))
        io = mx.array(np.stack([x[0]["is_outer"] for x in ch], axis=0))
        va = mx.array(np.stack([x[0]["mask"] for x in ch], axis=0))

        # Unblindfolded multi-scale Villar cube representation z_phys (192d)
        hu, key_u = model.encode(ta, tb, tc, gp, tm, co, io, va, pred_mask=None)
        fu, _ = model.pool_cube_villar(hu, key_u)

        # 100%-Core Blindfold (pm_core=1.0) counterfactual surprise + h_phys representation!
        pm1 = mx.concatenate([mx.broadcast_to(va[:, :, None], (B, 128, 81)), mx.zeros((B, 128, 8))], axis=2)
        hb, _ = model.encode(ta, tb, tc, gp, tm, co, io, va, pred_mask=pm1)
        hbp = hb[:, :, :81, :dp].astype(mx.float32)
        pa, pb = model.nll_a(hb[:, :, :81, :]).astype(mx.float32), model.nll_b(hb[:, :, :81, :]).astype(mx.float32)
        ta_s = mx.sign(ta[:, :, :81, 0].astype(mx.float32)) * mx.log1p(mx.abs(ta[:, :, :81, 0].astype(mx.float32)))
        tb_s = mx.sign(tb[:, :, :81, 0].astype(mx.float32)) * mx.log1p(mx.abs(tb[:, :, :81, 0].astype(mx.float32)))
        sa = mx.clip((ta_s - pa[..., 0]) * mx.exp(-mx.clip(pa[..., 1], -2.5, 2.8)), -18.0, 18.0)
        sb = mx.clip((tb_s - pb[..., 0]) * mx.exp(-mx.clip(pb[..., 1], -2.5, 2.8)), -18.0, 18.0)
        # Surprise peak stats + blindfold hidden state
        s_feat = mx.stack([mx.max(sa, axis=(1, 2)), mx.mean(sa, axis=(1, 2)), mx.max(sb, axis=(1, 2)), mx.mean(sb, axis=(1, 2))], axis=-1)
        fb = mx.concatenate([mx.mean(hbp, axis=(1, 2)), s_feat], axis=-1)
        mx.eval(fu, fb)
        z_unb_list.append(np.asarray(fu))
        z_pm1_list.append(np.asarray(fb))

    auc_unb = _ridge_probe_auroc(np.concatenate(z_unb_list, axis=0), y_lb)
    auc_pm1 = _ridge_probe_auroc(np.concatenate(z_pm1_list, axis=0), y_lb)

    gates = {
        "gate1_erank": {"value": round(erank, 2), "target": ">= 50.0", "pass": bool(erank >= 50.0)},
        "gate2_pm1_blindfold_auroc": {"value": round(auc_pm1, 4), "target": ">= 0.750", "pass": bool(auc_pm1 >= 0.75)},
        "gate3_val_nll_b": {"value": round(val_nll_b, 4), "max_spike": round(max_spike, 3), "target": "< -1.50 & spike==0", "pass": bool(val_nll_b < -1.50 and max_spike <= 0.0)},
        "gate4_unblindfold_lockbox_auroc": {"value": round(auc_unb, 4), "target": "> 0.834", "pass": bool(auc_unb > 0.834)},
        "gate5_domain_auroc": {"value": round(dom_auc, 4), "target": "< 0.700", "pass": bool(dom_auc < 0.70)},
        "eval_sec": round(time.time() - t0, 1),
    }
    gates["all_passed"] = all(gates[k]["pass"] for k in ("gate1_erank", "gate2_pm1_blindfold_auroc", "gate3_val_nll_b", "gate4_unblindfold_lockbox_auroc", "gate5_domain_auroc"))
    return gates


def main() -> None:
    ap = argparse.ArgumentParser(description="AstroCubeST v0.11.0 Pure MLX Stage-A 16k Diagnostic Gate Trainer")
    ap.add_argument("--contract", type=Path, default=ROOT / "data" / "v011_astc" / "contract_16384.json")
    ap.add_argument("--epochs", type=int, default=2)
    ap.add_argument("--micro-batch", type=int, default=4)
    ap.add_argument("--grad-accum", type=int, default=8)  # eff_batch = 32
    ap.add_argument("--lr", type=float, default=3.5e-4)
    ap.add_argument("--max-steps", type=int, default=0, help="Optional cap on optimizer steps for fast micro-validation")
    ap.add_argument("--out-ckpt", type=Path, default=ROOT / "checkpoints" / "astrocube_st_v011_stage_a.safetensors")
    ap.add_argument("--out-json", type=Path, default=ROOT / "runs" / "v011_stage_a_gates.json")
    args = ap.parse_args()

    contract = json.loads(args.contract.read_text())
    tr_reader = NativeMmapShardReader(ROOT / contract["train_shard"])
    va_reader = NativeMmapShardReader(ROOT / contract["val_shard"])
    tr_domains = np.load((ROOT / contract["train_shard"]).with_suffix(".domains.npy"))
    va_domains = np.load((ROOT / contract["val_shard"]).with_suffix(".domains.npy"))

    cfg = AstroCubeSTV11Config()
    model = AstroCubeSTV11MLX(cfg)
    # CRITICAL: Keep master weights & AdamW moments in float32 (bf16 master weights underflow at lr=3.5e-4!);
    # BF16Linear & bf16 attention activations still execute on M5 Max NAX TensorCores!
    mx.eval(model.parameters())
    n_params = sum(p.size for _, p in mnn.utils.tree_flatten(model.parameters()))

    steps_per_ep = tr_reader.n_cubes // (args.micro_batch * args.grad_accum)
    tot_steps = steps_per_ep * args.epochs
    if args.max_steps > 0:
        tot_steps = min(tot_steps, args.max_steps)
    warmup_steps = min(40, max(10, tot_steps // 20))
    warmup_sched = mopt.linear_schedule(args.lr * 0.05, args.lr, warmup_steps)
    cos_sched = mopt.cosine_decay(args.lr, max(tot_steps - warmup_steps, 1), end=args.lr * 0.05)
    sched = mopt.join_schedules([warmup_sched, cos_sched], [warmup_steps])
    opt = mopt.AdamW(learning_rate=sched, weight_decay=0.02)

    out_dir = ROOT / "runs" / "astro_cube_st_v11_stage_a"
    out_dir.mkdir(parents=True, exist_ok=True)
    stream_p = out_dir / "step_stream.jsonl"
    prog_p = out_dir / "live_progress.json"
    stream_p.write_text("")  # Fresh run stream

    # Warm-start detached FIFO queues (Q=128 per domain) for cube-level VICReg + CORAL + Villar Orthogonality!
    Q = 128
    dp, di = cfg.d_phys, cfg.d_inst
    idx0_all = np.where(tr_domains == 0)[0]
    idx1_all = np.where(tr_domains == 1)[0]
    q_phys_0 = np.zeros((Q, dp), dtype=np.float32)
    q_phys_1 = np.zeros((Q, dp), dtype=np.float32)
    q_inst = np.zeros((2 * Q, di), dtype=np.float32)
    for d_id, src_idx, dst_q in ((0, idx0_all[:Q], q_phys_0), (1, idx1_all[:Q], q_phys_1)):
        qb = tr_reader.gather_batch(src_idx.astype(np.int32), seed=101 + d_id, p_sign_flip=0.0, p_full_core_mask=0.0, p_block_mask=0.0, n_threads=4)
        for ss in range(0, Q, 8):
            ee = min(Q, ss + 8)
            hq, kq = model.encode(
                mx.array(qb["tok_a"][ss:ee]).astype(mx.bfloat16), mx.array(qb["tok_b"][ss:ee]).astype(mx.bfloat16),
                mx.array(qb["tok_c"][ss:ee]).astype(mx.bfloat16), mx.array(qb["gaia_p"][ss:ee]).astype(mx.bfloat16),
                mx.array(qb["times"][ss:ee]), mx.array(qb["coords"][ss:ee]),
                mx.array(qb["is_outer"][ss:ee]), mx.array(qb["valid"][ss:ee]), pred_mask=None,
            )
            zp, zi = model.pool_cube_villar(hq, kq)
            mx.eval(zp, zi)
            dst_q[ss:ee] = np.asarray(zp)
            q_inst[d_id * Q + ss : d_id * Q + ee] = np.asarray(zi)
    ptr0, ptr1, ptri = 0, 0, 0

    print(
        f"=== AstroCubeSTWM v0.11.4 Pure Apple MLX Stage-A Diagnostic Gate ===\n"
        f"  Params: {n_params/1e6:.2f}M | Native L=128 S=89 D_qk=D_v=64 NAX | Villar Peak-Minus-Bg + 800d Peak-Patch AE + Unit-Scale Iso/CORAL/GRL\n"
        f"  Contract SHA: {contract['train_sha']} | Train: {tr_reader.n_cubes:,} ({contract['train_live_s3']:,} Live S3) | Val: {va_reader.n_cubes:,}\n"
        f"  Epochs: {args.epochs} ({tot_steps} opt steps @ eff_batch={args.micro_batch*args.grad_accum})",
        flush=True,
    )

    def _loss_fn(m, ta, tb, tc, gp, tm, co, io, va, pm, dom, qp0, qp1, qi):
        tot, nll_a, nll_b, nll_c, zp, zi = m.pretrain_nll_loss(
            ta, tb, tc, gp, tm, co, io, va, pm, domain_ids=dom, q_phys_0=qp0, q_phys_1=qp1, q_inst=qi,
        )
        return tot, (nll_a, nll_b, nll_c, zp, zi)

    vg = mnn.value_and_grad(model, _loss_fn)

    # CRITICAL MLX RULE: Must declare inputs=model.state, outputs=model.state in mx.compile!
    # Otherwise MLX captures step-0 weights as frozen constants inside the compiled graph!
    @partial(mx.compile, inputs=model.state, outputs=model.state)
    def _micro_grad(ta, tb, tc, gp, tm, co, io, va, pm, dom, qp0, qp1, qi):
        (tot, aux), grads = vg(model, ta, tb, tc, gp, tm, co, io, va, pm, dom, qp0, qp1, qi)
        return tot, aux[0], aux[1], aux[2], aux[3], aux[4], grads

    rng = np.random.default_rng(2026)
    t0 = time.time()
    step = 0
    max_spike = 0.0
    prev_loss = None

    for ep in range(args.epochs):
        perm = rng.permutation(tr_reader.n_cubes).astype(np.int32)
        for s_i in range(steps_per_ep):
            if args.max_steps > 0 and step >= args.max_steps:
                break
            step += 1
            base_i = s_i * args.micro_batch * args.grad_accum
            acc_grads = None
            l_tot_s, la_s, lb_s, lc_s = 0.0, 0.0, 0.0, 0.0
            qp0_mx = mx.array(q_phys_0)
            qp1_mx = mx.array(q_phys_1)
            qi_mx = mx.array(q_inst)
            step_zp, step_zi, step_dom = [], [], []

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
                # v0.11.2 Domain Invariance Aug: 55% Stream-C dropout + ±9% temporal span jitter on half of microbatches
                tc_np = b["tok_c"].copy()
                tm_np = b["times"].copy()
                if (g_i % 2) == 0:
                    drop_c = rng.random(len(idx)) < 0.55
                    if np.any(drop_c):
                        tc_np[drop_c] = 0.0
                    t_scale = rng.uniform(0.91, 1.09, size=(len(idx), 1)).astype(np.float32)
                    tm_np = tm_np * t_scale
                dom_np = tr_domains[idx].astype(np.float32)

                lt, la, lb, lc, zp_b, zi_b, grads = _micro_grad(
                    mx.array(b["tok_a"]).astype(mx.bfloat16),
                    mx.array(b["tok_b"]).astype(mx.bfloat16),
                    mx.array(tc_np).astype(mx.bfloat16),
                    mx.array(b["gaia_p"]).astype(mx.bfloat16),
                    mx.array(tm_np),
                    mx.array(b["coords"]),
                    mx.array(b["is_outer"]),
                    mx.array(b["valid"]),
                    mx.array(b["pred_mask"]),
                    mx.array(dom_np),
                    qp0_mx,
                    qp1_mx,
                    qi_mx,
                )
                acc_grads = grads if acc_grads is None else mnn.utils.tree_map(lambda a, c: a + c, acc_grads, grads)
                mx.eval(lt, la, lb, lc, zp_b, zi_b, acc_grads)
                l_tot_s += float(lt) / args.grad_accum
                la_s += float(la) / args.grad_accum
                lb_s += float(lb) / args.grad_accum
                lc_s += float(lc) / args.grad_accum
                step_zp.append(np.asarray(zp_b))
                step_zi.append(np.asarray(zi_b))
                step_dom.append(dom_np)

            # Update detached FIFO queues with this step's 32 fresh cube embeddings!
            zp_all = np.concatenate(step_zp, axis=0)
            zi_all = np.concatenate(step_zi, axis=0)
            dm_all = np.concatenate(step_dom, axis=0)
            for row_p, row_i, d_v in zip(zp_all, zi_all, dm_all):
                if d_v < 0.5:
                    q_phys_0[ptr0] = row_p
                    ptr0 = (ptr0 + 1) % Q
                else:
                    q_phys_1[ptr1] = row_p
                    ptr1 = (ptr1 + 1) % Q
                q_inst[ptri] = row_i
                ptri = (ptri + 1) % (2 * Q)

            scale = 1.0 / float(args.grad_accum)
            acc_grads = mnn.utils.tree_map(lambda g: g * scale, acc_grads)
            acc_grads, gnorm = mopt.clip_grad_norm(acc_grads, max_norm=1.0)
            opt.update(model, acc_grads)
            mx.eval(model.parameters(), opt.state, gnorm)

            if step >= 5 and prev_loss is not None and (l_tot_s - prev_loss) > 1.5:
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
            if step % 5 == 0 or step == 1 or step == tot_steps:
                prog_p.write_text(json.dumps({
                    "status": "running", "epoch": ep + 1, "total_epochs": args.epochs,
                    "step": step, "total_steps": tot_steps, "pct": round(pct, 1),
                    "sps": round(sps, 3), "eta_min": round(eta_m, 1),
                    "loss": round(l_tot_s, 4), "nllA": round(la_s, 4), "nllB": round(lb_s, 4), "nllC": round(lc_s, 4),
                    "gn": round(float(gnorm), 3), "contract_sha": contract["train_sha"],
                }, indent=2))
            if step % 25 == 0 or step == 1 or step == tot_steps:
                print(
                    f"  [AstroCubeSTWM v0.11.4 Ep {ep+1}/{args.epochs} Step {step:4d}/{tot_steps}] "
                    f"loss={l_tot_s:+.4f} (A={la_s:+.3f} B={lb_s:+.3f} C={lc_s:+.3f}) | "
                    f"gn={float(gnorm):.2f} | {sps:.2f} st/s | ETA {eta_m:.1f}m",
                    flush=True,
                )
        if args.max_steps > 0 and step >= args.max_steps:
            break
        # Mid-run diagnostic after Epoch 1 (catch eRank or domain-leak issues early!)
        if ep == 0 and args.epochs >= 2:
            idx_m = np.arange(min(va_reader.n_cubes, 256), dtype=np.int32)
            vm = va_reader.gather_batch(idx_m, seed=4242, p_sign_flip=0.0, p_full_core_mask=0.0, p_block_mask=0.0, n_threads=4)
            zm = []
            for ss in range(0, len(idx_m), 8):
                ee = min(len(idx_m), ss + 8)
                hm, km = model.encode(
                    mx.array(vm["tok_a"][ss:ee]).astype(mx.bfloat16), mx.array(vm["tok_b"][ss:ee]).astype(mx.bfloat16),
                    mx.array(vm["tok_c"][ss:ee]).astype(mx.bfloat16), mx.array(vm["gaia_p"][ss:ee]).astype(mx.bfloat16),
                    mx.array(vm["times"][ss:ee]), mx.array(vm["coords"][ss:ee]),
                    mx.array(vm["is_outer"][ss:ee]), mx.array(vm["valid"][ss:ee]), pred_mask=None,
                )
                pm, _ = model.pool_cube_villar(hm, km)
                mx.eval(pm)
                zm.append(np.asarray(pm))
            Zm = np.concatenate(zm, axis=0)
            er1 = _compute_erank_np(Zm)
            da1 = _ridge_probe_auroc(Zm, va_domains[:len(idx_m)])
            print(f"  >>> [Ep 1 Midpoint Gate Check on h_phys] eRank={er1:.2f} (target>=50) | dom_AUROC={da1:.4f} (target<0.70)", flush=True)

    # Deterministic Validation Student-t NLL_B
    val_lb_list = []
    idx_va = np.arange(min(va_reader.n_cubes, 512), dtype=np.int32)
    vb = va_reader.gather_batch(idx_va, seed=9999, p_sign_flip=0.0, p_full_core_mask=0.30, p_block_mask=0.35, n_threads=8)
    for s in range(0, len(idx_va), 8):
        e = min(len(idx_va), s + 8)
        _, _, lb, _, _, _ = model.pretrain_nll_loss(
            mx.array(vb["tok_a"][s:e]).astype(mx.bfloat16),
            mx.array(vb["tok_b"][s:e]).astype(mx.bfloat16),
            mx.array(vb["tok_c"][s:e]).astype(mx.bfloat16),
            mx.array(vb["gaia_p"][s:e]).astype(mx.bfloat16),
            mx.array(vb["times"][s:e]),
            mx.array(vb["coords"][s:e]),
            mx.array(vb["is_outer"][s:e]),
            mx.array(vb["valid"][s:e]),
            mx.array(vb["pred_mask"][s:e]),
        )
        mx.eval(lb)
        val_lb_list.append(float(lb))
    val_nll_b = float(np.mean(val_lb_list))

    # Save weights & run ALL 5 Mandatory Diagnostic Gates!
    args.out_ckpt.parent.mkdir(parents=True, exist_ok=True)
    model.save_weights(str(args.out_ckpt))
    gates = _evaluate_5_gates(model, va_reader, va_domains, val_nll_b, max_spike)
    out = {
        "version": "AstroCubeSTWM-v0.11.4-StageA",
        "contract_sha": contract["train_sha"],
        "train_sec": round(time.time() - t0, 1),
        "val_nll_b": round(val_nll_b, 4),
        "gates": gates,
    }
    args.out_json.write_text(json.dumps(out, indent=2))
    prog_p.write_text(json.dumps({
        "status": "complete", "epoch": args.epochs, "total_epochs": args.epochs,
        "step": tot_steps, "total_steps": tot_steps, "pct": 100.0, "eta_min": 0.0,
        "val_nll_b": round(val_nll_b, 4), "gates": gates, "contract_sha": contract["train_sha"],
    }, indent=2))
    print("\n=== AstroCubeSTWM v0.11.0 Stage-A 5-Gate Report ===")
    print(json.dumps(out, indent=2))
    tr_reader.close()
    va_reader.close()


if __name__ == "__main__":
    main()
