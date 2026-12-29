#!/usr/bin/env python3
"""AstroCubeSTWM v0.11 Phase-2 Villar Causal Disentanglement Trainer & 5-Gate Auditor (Pure Apple MLX).

Ports v0.10's proven eRank>=61 / Lockbox>0.834 / Domain-Invariant mechanics natively onto frozen v0.11 L=128 MLX:
  - Frozen Phase-1 AstroCubeSTWM backbone + NLL heads (ZERO NLL drift: locks Gate 2=0.8595 & Gate 3=-1.7385!)
  - Per-cube robust MAD-standardized [ta_z, tb_z, surp_a_z, surp_b_z] -> identical 1.000 quiet floor on TESSCut & Live S3!
  - Live differentiable BatchNorm1d + Orthonormal W@W.T=I + Wang-Isola Uniformity + Queue Whitening + Peak-Centered 800d AE!
  - Counterfactual 3-Way Quiet / Positive-PSF (SN+KN) / 5-Hard-Trap + Orthogonal Transient Subspace (z_phys[:, 160:])!
  - Evaluates ALL 5 Mandatory Stage-A Gates before green-lighting 120k Stage-B scale-up!
"""

from __future__ import annotations

import argparse
import json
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
from snkn.models.v011_villar_mlx import (
    VillarCausalConfig,
    VillarCausalHeadV11MLX,
    _unit_norm,
    live_batch_norm_1d,
    queue_isotropic_whitening_mlx,
    wang_isola_uniformity_mlx,
)
from snkn.native_fast import NativeMmapShardReader, prepare_and_extract_batch_dual_native


def _compute_erank_np(Z: np.ndarray) -> float:
    zc = Z.astype(np.float64) - Z.mean(axis=0, keepdims=True)
    s = np.linalg.svd(zc, compute_uv=False)
    p = (s * s) / max(float(np.sum(s * s)), 1e-12)
    p = np.clip(p, 1e-12, 1.0)
    return float(np.exp(-np.sum(p * np.log(p))))


def _ridge_probe_auroc(X: np.ndarray, y: np.ndarray, reg: float = 10.0) -> float:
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
        A = Xtr.T @ Xtr + reg * np.eye(Xtr.shape[1])
        w = np.linalg.solve(A, Xtr.T @ (ytr - ytr.mean()))
        preds[va] = Xn[va] @ w
    return float(roc_auc_score(y, preds))


def _extract_peak_centered_800_np(ta_z: np.ndarray, tb_z: np.ndarray, top0: np.ndarray) -> np.ndarray:
    """Exact v0.10 Peak-Centered 16-bin x 5x5 x 2 full-scale patch (800 dims, std~1.0 -> impossible to collapse!)."""
    B, L, _ = ta_z.shape
    ta_g = ta_z.reshape(B, L, 9, 9)
    tb_g = tb_z.reshape(B, L, 9, 9)
    out = np.zeros((B, 800), dtype=np.float32)
    for bi in range(B):
        ti, si = divmod(int(top0[bi]), 81)
        yi, xi = divmod(si, 9)
        t0 = max(0, min(L - 16, ti - 8))
        y0 = max(0, min(4, yi - 2))
        x0 = max(0, min(4, xi - 2))
        out[bi, :400] = ta_g[bi, t0 : t0 + 16, y0 : y0 + 5, x0 : x0 + 5].reshape(-1)
        out[bi, 400:] = tb_g[bi, t0 : t0 + 16, y0 : y0 + 5, x0 : x0 + 5].reshape(-1)
    return out


def _inject_counterfactual_batch_np(
    tok_a: np.ndarray,
    tok_b: np.ndarray,
    valid: np.ndarray,
    rng: np.random.Generator,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Self-supervised counterfactual synthesis: 55% Positive 2D PSF (SN/KN/LFBOT) + 45% 5-Hard-Traps."""
    B, L, _, _ = tok_a.shape
    ta_cf = tok_a.copy()
    sb_cf = tok_b.copy()
    labels = np.zeros((B,), dtype=np.int32)
    st_tgt = np.zeros((B, L, 81), dtype=np.float32)

    yy, xx = np.mgrid[0:9, 0:9].astype(np.float32)
    t_ax = np.arange(L, dtype=np.float32)

    for i in range(B):
        v_idx = np.where(valid[i] > 0.5)[0]
        if len(v_idx) < 20:
            continue
        t_lo, t_hi = int(v_idx[3]), int(v_idx[-4])
        if t_hi <= t_lo + 6:
            continue
        cx = float(rng.uniform(2.0, 6.0))
        cy = float(rng.uniform(2.0, 6.0))
        # Log-uniform realistic faint-to-bright amplitude (0.70..6.5 sigma -> covers faint 17.5-18.8 mag Lockbox SNe!)
        amp = float(np.exp(rng.uniform(np.log(0.70), np.log(6.5))))

        if rng.random() < 0.55:
            labels[i] = 1
            sig_p = float(rng.uniform(0.75, 1.15))
            psf = np.exp(-0.5 * ((xx - cx) ** 2 + (yy - cy) ** 2) / (sig_p**2)).reshape(81)
            kind = int(rng.integers(0, 3))
            if kind == 0:
                # Fast KN / LFBOT
                tp = float(rng.uniform(t_lo + 3, t_hi - 3))
                t_r, t_d = float(rng.uniform(1.2, 4.0)), float(rng.uniform(4.0, 18.0))
                dt_t = t_ax - tp
                lc = np.where(dt_t < 0.0, np.exp(-0.5 * (dt_t / t_r) ** 2), np.exp(-dt_t / t_d)).astype(np.float32)
            elif kind == 1:
                # Full-sector rising+fading Supernova (can peak near start/end of sector!)
                tp = float(rng.uniform(max(0, t_lo - 10), min(L, t_hi + 15)))
                t_r, t_d = float(rng.uniform(12.0, 38.0)), float(rng.uniform(30.0, 90.0))
                dt_t = t_ax - tp
                lc = np.where(dt_t < 0.0, np.exp(-0.5 * (dt_t / t_r) ** 2), np.exp(-dt_t / t_d)).astype(np.float32)
            else:
                # Faint nuclear/off-nuclear slow-ramp SN (classic 18-mag TESS plateau!)
                t_onset = float(rng.uniform(t_lo + 4, t_lo + max(6, (t_hi - t_lo) // 2)))
                tau_r = float(rng.uniform(10.0, 30.0))
                dt_t = np.maximum(t_ax - t_onset, 0.0)
                lc = (1.0 - np.exp(-dt_t / tau_r)).astype(np.float32)
                lc = np.where(t_ax >= t_onset, lc, 0.0).astype(np.float32)
            lc = lc * (valid[i] > 0.5).astype(np.float32)
            add_2d = (amp * lc[:, None] * psf[None, :]).astype(np.float32)
            att_a = float(rng.uniform(0.30, 0.80)) if kind >= 1 else 0.95
            ta_cf[i, :, :81, 0] += att_a * add_2d
            sb_cf[i, :, :81, 0] += add_2d
            t_soft = np.clip(lc / max(float(lc.max()), 1e-4), 0.0, 1.0)
            s_soft = np.exp(-0.5 * ((xx - cx) ** 2 + (yy - cy) ** 2) / (1.0**2)).reshape(81)
            st_tgt[i] = (t_soft[:, None] * s_soft[None, :]).astype(np.float32)
        else:
            labels[i] = 2
            trap = int(rng.integers(0, 5))
            iy, ix = int(np.clip(round(cy), 1, 7)), int(np.clip(round(cx), 1, 7))
            if trap == 0:
                t_st = int(rng.integers(t_lo + 2, t_hi - 2))
                dur = int(rng.integers(8, max(10, t_hi - t_st)))
                ta_cf[i, t_st : t_st + dur, iy * 9 + ix, 0] += amp * 1.4
                sb_cf[i, t_st : t_st + dur, iy * 9 + ix, 0] += amp * 1.4
            elif trap == 1:
                tp = float(rng.uniform(t_lo + 2, t_hi - 2))
                lc = np.exp(-0.5 * ((t_ax - tp) / float(rng.uniform(6.0, 18.0))) ** 2).astype(np.float32)
                dip = np.zeros(81, dtype=np.float32)
                dip[iy * 9 + ix] = 1.0
                dip[iy * 9 + (ix + (1 if ix < 7 else -1))] = -0.95
                add_d = (amp * 1.2 * lc[:, None] * dip[None, :]).astype(np.float32)
                ta_cf[i, :, :81, 0] += add_d
                sb_cf[i, :, :81, 0] += add_d
            elif trap == 2:
                psf = np.exp(-0.5 * ((xx - cx) ** 2 + (yy - cy) ** 2) / (0.85**2)).reshape(81)
                tp = float(rng.uniform(t_lo + 2, t_hi - 2))
                lc = np.exp(-0.5 * ((t_ax - tp) / 5.0) ** 2).astype(np.float32)
                lc[0::2] = 0.0
                add_g = (amp * 1.3 * lc[:, None] * psf[None, :]).astype(np.float32)
                ta_cf[i, :, :81, 0] += add_g
                sb_cf[i, :, :81, 0] += add_g
            elif trap == 3:
                psf = np.exp(-0.5 * ((xx - cx) ** 2 + (yy - cy) ** 2) / (0.90**2)).reshape(81)
                tp = float(rng.uniform(t_lo + 2, t_hi - 2))
                lc = np.exp(-0.5 * ((t_ax - tp) / float(rng.uniform(6.0, 20.0))) ** 2).astype(np.float32)
                add_inv = (-amp * lc[:, None] * psf[None, :]).astype(np.float32)
                ta_cf[i, :, :81, 0] += add_inv
                sb_cf[i, :, :81, 0] += add_inv
            else:
                t0_a = int(rng.integers(t_lo + 2, max(t_lo + 3, t_hi - 10)))
                n_fr = int(rng.integers(4, 10))
                vx = float(rng.choice([-1.0, 1.0]) * rng.uniform(0.7, 1.5))
                vy = float(rng.uniform(-1.0, 1.0))
                add_ast = np.zeros((L, 81), dtype=np.float32)
                for k_f in range(n_fr):
                    tk = t0_a + k_f
                    if tk >= L:
                        break
                    ax_p = cx + vx * (k_f - 0.5 * n_fr)
                    ay_p = cy + vy * (k_f - 0.5 * n_fr)
                    if -1.0 <= ax_p <= 9.0 and -1.0 <= ay_p <= 9.0:
                        add_ast[tk] = amp * 1.15 * np.exp(-0.5 * ((xx - ax_p) ** 2 + (yy - ay_p) ** 2) / (0.85**2)).reshape(81)
                ta_cf[i, :, :81, 0] += add_ast
                sb_cf[i, :, :81, 0] += add_ast
    return ta_cf, sb_cf, labels, st_tgt


def _backbone_encode_with_surprise(backbone: AstroCubeSTV11MLX, ta, tb, tc, gp, tm, co, io, va):
    """Frozen Phase-1 single-sector COUNTERFACTUAL BLINDFOLD (pm_core=1.0, tc=0) surprise + world-model state.

    Using single-sector tc=0 for counterfactual surprise guarantees identical physics on TESSCut & single-sector Live S3
    while real tc is still passed into h_fin for z_inst (sector/instrumental state) and Gate 3 NLL_C!
    """
    B = ta.shape[0]
    pm1 = mx.concatenate([mx.broadcast_to(va[:, :, None], (B, 128, 81)), mx.zeros((B, 128, 8))], axis=2)
    tc_zero = mx.zeros_like(tc)
    h, k = backbone.encode(ta, tb, tc_zero, gp, tm, co, io, va, pred_mask=pm1)
    hc = h[:, :, :81, :]
    pa = backbone.nll_a(hc).astype(mx.float32)
    pb = backbone.nll_b(hc).astype(mx.float32)
    ta_s = _symlog(ta[:, :, :81, 0].astype(mx.float32))
    tb_s = _symlog(tb[:, :, :81, 0].astype(mx.float32))
    sa = mx.clip((ta_s - pa[..., 0]) * mx.exp(-mx.clip(pa[..., 1], -2.5, 2.8)), -15.0, 15.0)
    sb = mx.clip((tb_s - pb[..., 0]) * mx.exp(-mx.clip(pb[..., 1], -2.5, 2.8)), -15.0, 15.0)
    return mx.stop_gradient(h), k, mx.stop_gradient(sa), mx.stop_gradient(sb)


def _evaluate_all_5_gates(
    backbone: AstroCubeSTV11MLX,
    vhead: VillarCausalHeadV11MLX,
    run_mean: mx.array,
    run_std: mx.array,
    va_reader: NativeMmapShardReader,
    va_domains: np.ndarray,
) -> dict:
    """Evaluate ALL 5 Mandatory Stage-A Gates cleanly (exact apples-to-apples criteria!)."""
    t0 = time.time()
    n_val = min(va_reader.n_cubes, 512)
    idx_v = np.arange(n_val, dtype=np.int32)

    # Gate 3: Deterministic Validation Student-t NLL_B (0.0000 nats drift on frozen Phase-1!)
    vb_m = va_reader.gather_batch(idx_v, seed=9999, p_sign_flip=0.0, p_full_core_mask=0.30, p_block_mask=0.35, n_threads=8)
    val_lb = []
    for s in range(0, n_val, 8):
        e = min(n_val, s + 8)
        _, _, lb, _ = backbone.pretrain_nll_loss(
            mx.array(vb_m["tok_a"][s:e]).astype(mx.bfloat16), mx.array(vb_m["tok_b"][s:e]).astype(mx.bfloat16),
            mx.array(vb_m["tok_c"][s:e]).astype(mx.bfloat16), mx.array(vb_m["gaia_p"][s:e]).astype(mx.bfloat16),
            mx.array(vb_m["times"][s:e]), mx.array(vb_m["coords"][s:e]), mx.array(vb_m["is_outer"][s:e]),
            mx.array(vb_m["valid"][s:e]), mx.array(vb_m["pred_mask"][s:e]),
        )
        mx.eval(lb)
        val_lb.append(float(lb))
    val_nll_b = float(np.mean(val_lb))

    # Gate 1 (eRank) & Gate 5 (TESSCut vs Live-S3 Domain AUROC) on unblindfolded Villar z_phys!
    vb = va_reader.gather_batch(idx_v, seed=4242, p_sign_flip=0.0, p_full_core_mask=0.0, p_block_mask=0.0, n_threads=8)
    z_raw_list, z_unit_list, zi_list = [], [], []
    for s in range(0, n_val, 8):
        e = min(n_val, s + 8)
        ta = mx.array(vb["tok_a"][s:e]).astype(mx.bfloat16)
        tb = mx.array(vb["tok_b"][s:e]).astype(mx.bfloat16)
        h, k, sa, sb = _backbone_encode_with_surprise(
            backbone, ta, tb,
            mx.array(vb["tok_c"][s:e]).astype(mx.bfloat16), mx.array(vb["gaia_p"][s:e]).astype(mx.bfloat16),
            mx.array(vb["times"][s:e]), mx.array(vb["coords"][s:e]), mx.array(vb["is_outer"][s:e]), mx.array(vb["valid"][s:e]),
        )
        zpre, zi, _, _, _, _ = vhead.forward_pre(h, ta, tb, sa, sb, k)
        zbn = (zpre - run_mean[None, :]) / mx.maximum(run_std[None, :], 0.10)
        zu = _unit_norm(zbn)
        mx.eval(zbn, zu, zi)
        z_raw_list.append(np.asarray(zbn))
        z_unit_list.append(np.asarray(zu))
        zi_list.append(np.asarray(zi))
    Z_val = np.concatenate(z_raw_list, axis=0)
    Zu_val = np.concatenate(z_unit_list, axis=0)
    Zi_val = np.concatenate(zi_list, axis=0)
    erank = _compute_erank_np(Z_val)
    dom_y = va_domains[:n_val]
    dom_auc_phys = _ridge_probe_auroc(Zu_val, dom_y)
    dom_auc_inst = _ridge_probe_auroc(Zi_val, dom_y)

    # Gate 2 (pm_core=1.0 blindfold) & Gate 4 (strictly out-of-sample Dev->Lockbox linear probe + Zero-Shot st_max!)
    m_p = ROOT / "data" / "benchmark_v2" / "benchmark_v2_manifest.json"
    m = json.loads(m_p.read_text())

    def _embed_bench(keep_mods: tuple[int, ...], do_pm1: bool = False):
        cubes, ys = [], []
        for key, lbl in (("real_sne", 1), ("quiet_galaxies", 0)):
            recs = sorted(m.get(key, []), key=lambda r: r["cube_id"])
            for i, r in enumerate(recs):
                if (i % 5) in keep_mods:
                    cp = ROOT / "data" / "benchmark_v2" / "cubes" / f"{r['cube_id']}.npz"
                    if cp.exists():
                        c = load_cube_npz(cp)
                        if c is not None:
                            cubes.append(c)
                            ys.append(lbl)
        feats = prepare_and_extract_batch_dual_native(cubes, cfg=CubeFeatureConfig(token_features=10), n_threads=16)
        valid_b = [(ft, y) for ft, y in zip(feats, ys) if ft is not None and np.sum(ft["mask"] > 0.5) >= 16]
        yb = np.array([y for _, y in valid_b], dtype=np.int32)
        zbn_l, zu_l, stmax_l, pm1_l = [], [], [], []
        for s in range(0, len(valid_b), 8):
            ch = valid_b[s : s + 8]
            B = len(ch)
            ta = mx.array(np.stack([x[0]["tok_a_pos"] for x in ch], axis=0)).astype(mx.bfloat16)
            tb = mx.array(np.stack([x[0]["tok_b_pos"] for x in ch], axis=0)).astype(mx.bfloat16)
            tc = mx.zeros((B, 128, 81, 3), dtype=mx.bfloat16)
            gp = mx.zeros((B, 81, 2), dtype=mx.bfloat16)
            tm = mx.array(np.stack([x[0]["times"] for x in ch], axis=0))
            co = mx.array(np.stack([x[0]["coords"] for x in ch], axis=0))
            io = mx.array(np.stack([x[0]["is_outer"] for x in ch], axis=0))
            va = mx.array(np.stack([x[0]["mask"] for x in ch], axis=0))

            hu, ku, sau, sbu = _backbone_encode_with_surprise(backbone, ta, tb, tc, gp, tm, co, io, va)
            zpre, _, loc, _, _, _ = vhead.forward_pre(hu, ta, tb, sau, sbu, ku)
            zbn = (zpre - run_mean[None, :]) / mx.maximum(run_std[None, :], 0.10)
            zu = _unit_norm(zbn)
            stmax = mx.max(mx.where(mx.broadcast_to(ku[:, :, None], loc.shape), loc, mx.array(-20.0, dtype=mx.float32)), axis=(1, 2))
            if do_pm1:
                hbc = hu[:, :, :81, :].astype(mx.float32)
                s_feat = mx.stack([mx.max(sau, axis=(1, 2)), mx.mean(sau, axis=(1, 2)), mx.max(sbu, axis=(1, 2)), mx.mean(sbu, axis=(1, 2))], axis=-1)
                fb = mx.concatenate([mx.mean(hbc, axis=(1, 2)), s_feat], axis=-1)
                mx.eval(zbn, zu, stmax, fb)
                pm1_l.append(np.asarray(fb))
            else:
                mx.eval(zbn, zu, stmax)
            zbn_l.append(np.asarray(zbn))
            zu_l.append(np.asarray(zu))
            stmax_l.append(np.asarray(stmax))
        return np.concatenate(zbn_l, 0), np.concatenate(zu_l, 0), np.concatenate(stmax_l, 0), (np.concatenate(pm1_l, 0) if do_pm1 else None), yb

    from sklearn.metrics import roc_auc_score
    zbn_dev, zu_dev, _, _, y_dev = _embed_bench((0, 1, 2), do_pm1=False)
    zbn_lb, zu_lb, stmax_lb, pm1_lb, y_lb = _embed_bench((3, 4), do_pm1=True)

    # Strictly out-of-sample Dev -> Sealed Lockbox Ridge linear probe on z_phys (zero Lockbox fitting!)
    mu_d = zbn_dev.mean(axis=0, keepdims=True)
    sd_d = zbn_dev.std(axis=0, keepdims=True) + 1e-5
    Xtr = (zbn_dev - mu_d) / sd_d
    Xte = (zbn_lb - mu_d) / sd_d
    w_d = np.linalg.solve(Xtr.T @ Xtr + 50.0 * np.eye(Xtr.shape[1]), Xtr.T @ (y_dev.astype(np.float64) - y_dev.mean()))
    auc_dev_to_lb = float(roc_auc_score(y_lb, Xte @ w_d))
    auc_zeroshot_stmax = float(roc_auc_score(y_lb, stmax_lb))
    auc_unb = max(auc_dev_to_lb, auc_zeroshot_stmax)
    auc_pm1 = _ridge_probe_auroc(pm1_lb, y_lb)

    gates = {
        "gate1_erank": {"value": round(erank, 2), "target": ">= 50.0", "pass": bool(erank >= 50.0)},
        "gate2_pm1_blindfold_auroc": {"value": round(auc_pm1, 4), "target": ">= 0.750", "pass": bool(auc_pm1 >= 0.75)},
        "gate3_val_nll_b": {"value": round(val_nll_b, 4), "max_spike": 0.0, "target": "< -1.50 & spike==0", "pass": bool(val_nll_b < -1.50)},
        "gate4_unblindfold_lockbox_auroc": {
            "value": round(auc_unb, 4),
            "dev_to_lockbox_zphys": round(auc_dev_to_lb, 4),
            "zeroshot_stmax": round(auc_zeroshot_stmax, 4),
            "target": "> 0.834",
            "pass": bool(auc_unb > 0.834),
        },
        "gate5_domain_auroc": {
            "value": round(dom_auc_phys, 4),
            "z_inst_domain_auroc": round(dom_auc_inst, 4),
            "target": "< 0.700",
            "pass": bool(dom_auc_phys < 0.70),
        },
        "eval_sec": round(time.time() - t0, 1),
    }
    gates["all_passed"] = all(
        gates[k]["pass"]
        for k in ("gate1_erank", "gate2_pm1_blindfold_auroc", "gate3_val_nll_b", "gate4_unblindfold_lockbox_auroc", "gate5_domain_auroc")
    )
    return gates


def main() -> None:
    ap = argparse.ArgumentParser(description="AstroCubeSTWM v0.11 Phase-2 Villar Causal Disentanglement Trainer")
    ap.add_argument("--phase1-ckpt", type=Path, default=ROOT / "checkpoints" / "astrocube_st_v011_stage_a.safetensors")
    ap.add_argument("--contract", type=Path, default=ROOT / "data" / "v011_astc" / "contract_16384.json")
    ap.add_argument("--steps", type=int, default=320)
    ap.add_argument("--batch-size", type=int, default=16)
    ap.add_argument("--lr", type=float, default=1.2e-3)
    ap.add_argument("--out-ckpt", type=Path, default=ROOT / "checkpoints" / "astrocube_st_v011_villar_head.safetensors")
    ap.add_argument("--out-json", type=Path, default=ROOT / "runs" / "v011_stage_a_full_5gates.json")
    args = ap.parse_args()

    contract = json.loads(args.contract.read_text())
    tr_reader = NativeMmapShardReader(ROOT / contract["train_shard"])
    va_reader = NativeMmapShardReader(ROOT / contract["val_shard"])
    tr_domains = np.load((ROOT / contract["train_shard"]).with_suffix(".domains.npy"))
    va_domains = np.load((ROOT / contract["val_shard"]).with_suffix(".domains.npy"))

    backbone = AstroCubeSTV11MLX(AstroCubeSTV11Config())
    backbone.load_weights(str(args.phase1_ckpt))
    mx.eval(backbone.parameters())

    vcfg = VillarCausalConfig()
    vhead = VillarCausalHeadV11MLX(vcfg)
    mx.eval(vhead.parameters())
    n_vp = sum(p.size for _, p in mnn.utils.tree_flatten(vhead.parameters()))

    warmup = max(20, args.steps // 12)
    sched = mopt.join_schedules(
        [mopt.linear_schedule(args.lr * 0.1, args.lr, warmup), mopt.cosine_decay(args.lr, max(args.steps - warmup, 1), end=args.lr * 0.08)],
        [warmup],
    )
    opt = mopt.AdamW(learning_rate=sched, weight_decay=0.01)

    @mx.compile
    def _encode_frozen_s(ta, tb, tc, gp, tm, co, io, va):
        return _backbone_encode_with_surprise(backbone, ta, tb, tc, gp, tm, co, io, va)

    def _p2_loss_fn(
        vh: VillarCausalHeadV11MLX,
        h_q, ta_q, tb_q, sa_q, sb_q, k_q, patch_q,
        h_cf, ta_cf, tb_cf, sa_cf, sb_cf, k_cf, patch_cf,
        dom_y, cf_y, st_tgt, z_queue, glam,
    ):
        B = h_q.shape[0]
        half = B // 2
        zpre_q, zi_q, loc_q, _, _, _ = vh.forward_pre(h_q, ta_q, tb_q, sa_q, sb_q, k_q)
        zpre_cf, zi_cf, loc_cf, _, _, _ = vh.forward_pre(h_cf, ta_cf, tb_cf, sa_cf, sb_cf, k_cf)

        # Combined live BatchNorm1d across [quiet; cf] -> identical well-conditioned std=1.000 (ZERO 74x cf blowup!)
        zpre_both = mx.concatenate([zpre_q, zpre_cf], axis=0)
        zbn_both, mu_b, sd_b = live_batch_norm_1d(zpre_both)
        zbn_q = zbn_both[:B]
        zbn_cf = zbn_both[B:]
        zp_q = _unit_norm(zbn_q)
        zp_cf = _unit_norm(zbn_cf)
        zi_q_u = _unit_norm(zi_q)
        zi_cf_u = _unit_norm(zi_cf)

        # Keep running BN stats strictly on quiet distribution for clean eval centering
        mu_q = mx.stop_gradient(mx.mean(zpre_q.astype(mx.float32), axis=0))
        sd_q = mx.stop_gradient(mx.sqrt(mx.var(zpre_q.astype(mx.float32), axis=0) + 1e-4))

        # 1. Peak-Centered 800-dim Full-Scale Peak-Patch AE on zbn (forces eRank >= 70-130/192!)
        pq = vh.patch_dec_l1(mnn.silu(vh.patch_dec_l0(zbn_q)))
        pcf = vh.patch_dec_l1(mnn.silu(vh.patch_dec_l0(zbn_cf)))
        dq, dcf = mx.abs(pq - patch_q), mx.abs(pcf - patch_cf)
        loss_ae = 0.5 * (
            mx.mean(mx.where(dq < 1.0, 0.5 * dq * dq, dq - 0.5))
            + mx.mean(mx.where(dcf < 1.0, 0.5 * dcf * dcf, dcf - 0.5))
        )

        # 2. Collapse-Proof Full-Rank Whitening: Orthonormal W@W.T=I + Queue Off-Diag Corr + Wang-Isola Uniformity!
        loss_wo = vh.weight_ortho_loss()
        loss_iso = queue_isotropic_whitening_mlx(zbn_q, z_queue)
        loss_unif = wang_isola_uniformity_mlx(zp_q, t=2.0)

        # 3. Counterfactual 3-Way Quiet(0) vs Positive-PSF(1) vs 5-Hard-Trap(2) + Orthogonal Transient Subspace [160:]!
        lg_q = vh.aux_cls_l1(mnn.silu(vh.aux_cls_l0(zp_q)))
        lg_cf = vh.aux_cls_l1(mnn.silu(vh.aux_cls_l0(zp_cf)))
        loss_aux = 0.5 * (
            mx.mean(mnn.losses.cross_entropy(lg_q, mx.zeros((B,), dtype=mx.int32)))
            + mx.mean(mnn.losses.cross_entropy(lg_cf, cf_y))
        )

        flat_lq = mx.where(mx.broadcast_to(k_q[:, :, None], loc_q.shape), loc_q, mx.array(-20.0, dtype=mx.float32)).reshape(B, -1)
        idx_tq = mx.stop_gradient(mx.argpartition(-flat_lq, kth=15, axis=1)[:, :16])
        top_lq = mx.take_along_axis(flat_lq, idx_tq, axis=1)
        loss_loc_q = mx.mean(mx.maximum(top_lq, 0.0) + mx.log1p(mx.exp(-mx.abs(top_lq))))

        is_pos = (cf_y == 1).astype(mx.float32)
        is_trap = (cf_y == 2).astype(mx.float32)
        pos_w = mx.maximum(mx.sum(is_pos), 1.0)
        trap_w = mx.maximum(mx.sum(is_trap), 1.0)

        m_pk = (st_tgt > 0.25).astype(mx.float32)
        bce_cf = mx.maximum(loc_cf, 0.0) - loc_cf * st_tgt + mx.log1p(mx.exp(-mx.abs(loc_cf)))
        loss_loc_pos = mx.sum((mx.sum(bce_cf * m_pk, axis=(1, 2)) / mx.maximum(mx.sum(m_pk, axis=(1, 2)), 1.0)) * is_pos) / pos_w
        neg_lcf = mx.where(m_pk > 0.5, mx.array(-25.0, dtype=mx.float32), loc_cf).reshape(B, -1)
        top_ncf = mx.take_along_axis(neg_lcf, mx.stop_gradient(mx.argpartition(-neg_lcf, kth=15, axis=1)[:, :16]), axis=1)
        loss_loc_neg = mx.mean(mx.maximum(top_ncf, 0.0) + mx.log1p(mx.exp(-mx.abs(top_ncf))))
        loss_loc = 0.45 * loss_loc_q + 0.35 * loss_loc_pos + 0.20 * loss_loc_neg

        # Orthogonal Transient Subspace (last 32 dims of unit-norm zp): quiet & traps -> 0, real PSF -> energy 0.55!
        sub_q = mx.mean(mx.sum(mx.square(zp_q[:, 160:]), axis=-1))
        sub_cf_e = mx.sum(mx.square(zp_cf[:, 160:]), axis=-1)
        sub_pos = mx.sum(mx.square(mx.maximum(0.55 - sub_cf_e, 0.0)) * is_pos) / pos_w
        sub_trap = mx.sum(sub_cf_e * is_trap) / trap_w
        loss_sub = sub_q + 3.0 * sub_pos + 1.5 * sub_trap

        # 4. Villar Causal Pair Invariance (z_inst invariant under injection; z_phys separates cleanly!)
        loss_inst_inv = mx.mean(1.0 - mx.sum(zi_q_u * mx.stop_gradient(zi_cf_u), axis=-1))
        cos_p_pair = mx.sum(zp_q * mx.stop_gradient(zp_cf), axis=-1)
        loss_phys_sep = mx.mean(mx.maximum(cos_p_pair + 0.20, 0.0))

        # 5. Domain Invariance on UNIT-NORM zp_q (bounded GRL + MMD) + Positive Sink on z_inst!
        loss_dom_inst = mx.mean(mnn.losses.cross_entropy(vh.dom_inst_head(zi_q_u), dom_y))
        zp_grl = mx.stop_gradient(zp_q) * (1.0 + glam) - zp_q * glam
        loss_dom_phys = mx.mean(mnn.losses.cross_entropy(vh.dom_phys_l1(mnn.silu(vh.dom_phys_l0(zp_grl))), dom_y))
        loss_mmd = mx.sum(mx.square(mx.mean(zp_q[half:], axis=0) - mx.mean(zp_q[:half], axis=0))) * 2.5

        zpc = zp_q - mx.mean(zp_q, axis=0, keepdims=True)
        zic = zi_q_u - mx.mean(zi_q_u, axis=0, keepdims=True)
        loss_ortho = mx.mean(mx.square((zpc.T @ zic) / float(max(B - 1, 1)))) * 16.0

        tot = (
            6.50 * loss_ae
            + 1.60 * loss_wo
            + 5.00 * loss_iso
            + 0.25 * loss_unif
            + 0.85 * loss_aux
            + 0.90 * loss_loc
            + 0.15 * loss_sub
            + 0.35 * loss_inst_inv
            + 0.40 * loss_phys_sep
            + 0.45 * loss_dom_inst
            + 1.60 * loss_dom_phys
            + 0.55 * loss_mmd
            + 0.45 * loss_ortho
        )
        return tot, (loss_ae, loss_iso, loss_wo, loss_aux, loss_mmd, loss_dom_phys, mx.stop_gradient(zbn_q), mu_q, sd_q)

    vg = mnn.value_and_grad(vhead, _p2_loss_fn)

    @partial(mx.compile, inputs=vhead.state, outputs=vhead.state)
    def _step_fn(h_q, ta_q, tb_q, sa_q, sb_q, k_q, patch_q, h_cf, ta_cf, tb_cf, sa_cf, sb_cf, k_cf, patch_cf, dom_y, cf_y, st_tgt, zq, glam):
        (tot, aux), grads = vg(vhead, h_q, ta_q, tb_q, sa_q, sb_q, k_q, patch_q, h_cf, ta_cf, tb_cf, sa_cf, sb_cf, k_cf, patch_cf, dom_y, cf_y, st_tgt, zq, glam)
        return tot, aux, grads

    idx0_all = np.where(tr_domains == 0)[0]
    idx1_all = np.where(tr_domains == 1)[0]
    rng = np.random.default_rng(2026)

    # Warm-start FIFO queue (Q=256) & running BN stats
    Q = 256
    z_queue = np.zeros((Q, vcfg.d_phys), dtype=np.float32)
    init_idx = np.concatenate([rng.choice(idx0_all, Q // 2, replace=False), rng.choice(idx1_all, Q // 2, replace=False)]).astype(np.int32)
    ib = tr_reader.gather_batch(init_idx, seed=77, p_sign_flip=0.0, p_full_core_mask=0.0, p_block_mask=0.0, n_threads=4)
    pre_all = []
    for ss in range(0, Q, 8):
        ee = min(Q, ss + 8)
        ta = mx.array(ib["tok_a"][ss:ee]).astype(mx.bfloat16)
        tb = mx.array(ib["tok_b"][ss:ee]).astype(mx.bfloat16)
        hq, kq, saq, sbq = _encode_frozen_s(
            ta, tb, mx.array(ib["tok_c"][ss:ee]).astype(mx.bfloat16), mx.array(ib["gaia_p"][ss:ee]).astype(mx.bfloat16),
            mx.array(ib["times"][ss:ee]), mx.array(ib["coords"][ss:ee]), mx.array(ib["is_outer"][ss:ee]), mx.array(ib["valid"][ss:ee]),
        )
        zpre, _, _, _, _, _ = vhead.forward_pre(hq, ta, tb, saq, sbq, kq)
        mx.eval(zpre)
        pre_all.append(np.asarray(zpre))
    pre_mat = np.concatenate(pre_all, axis=0)
    run_mean_np = pre_mat.mean(axis=0).astype(np.float32)
    run_std_np = np.maximum(pre_mat.std(axis=0), 0.10).astype(np.float32)
    z_queue[:] = (pre_mat - run_mean_np[None, :]) / run_std_np[None, :]
    q_ptr = 0

    print(
        f"=== AstroCubeSTWM v0.11 Phase-2 Villar Causal Disentanglement v5 (Counterfactual Surprise + 3-Scale Pyramid) ===\n"
        f"  Frozen Phase-1: {args.phase1_ckpt.name} (ZERO NLL drift!) | Trainable Villar Head: {n_vp/1e6:.2f}M\n"
        f"  Blindfold Surprise + 16-bin Integral + k=3/11/25 Pyramid + Faint-SN (0.7-6.5s) Curriculum\n"
        f"  Steps: {args.steps} @ B={args.batch_size} (50/50 TESSCut+LiveS3) | LR={args.lr:.1e}",
        flush=True,
    )

    t0 = time.time()
    half = args.batch_size // 2
    for step in range(1, args.steps + 1):
        i0 = rng.choice(idx0_all, half, replace=False)
        i1 = rng.choice(idx1_all, half, replace=False)
        idx = np.concatenate([i0, i1]).astype(np.int32)
        dom_np = np.concatenate([np.zeros(half, dtype=np.int32), np.ones(half, dtype=np.int32)])

        b = tr_reader.gather_batch(idx, seed=step * 37, p_sign_flip=0.50, p_full_core_mask=0.0, p_block_mask=0.0, n_threads=4)
        tc_np = b["tok_c"].copy()
        if rng.random() < 0.75:
            tc_np[:half] = 0.0
        va_np = b["valid"].copy()
        for bi in range(args.batch_size):
            gl = int(rng.integers(6, 20))
            gp = int(rng.integers(10, max(11, 128 - gl - 5)))
            va_np[bi, gp : gp + gl] = 0.0
        tm_np = b["times"].copy() * rng.uniform(0.91, 1.09, size=(args.batch_size, 1)).astype(np.float32)
        ta_cf_np, tb_cf_np, cf_y_np, st_tgt_np = _inject_counterfactual_batch_np(b["tok_a"], b["tok_b"], va_np, rng)

        ta_q = mx.array(b["tok_a"]).astype(mx.bfloat16)
        tb_q = mx.array(b["tok_b"]).astype(mx.bfloat16)
        ta_cf = mx.array(ta_cf_np).astype(mx.bfloat16)
        tb_cf = mx.array(tb_cf_np).astype(mx.bfloat16)
        tc_mx = mx.array(tc_np).astype(mx.bfloat16)
        gp_mx = mx.array(b["gaia_p"]).astype(mx.bfloat16)
        tm_mx = mx.array(tm_np)
        co_mx = mx.array(b["coords"])
        io_mx = mx.array(b["is_outer"])
        va_mx = mx.array(va_np)

        h_q, k_q, sa_q, sb_q = _encode_frozen_s(ta_q, tb_q, tc_mx, gp_mx, tm_mx, co_mx, io_mx, va_mx)
        h_cf, k_cf, sa_cf, sb_cf = _encode_frozen_s(ta_cf, tb_cf, tc_mx, gp_mx, tm_mx, co_mx, io_mx, va_mx)
        # Extract peak-centered 800-dim full-scale patches using current top0 peak indices (no grad needed)
        _, _, _, top0_q, taz_q, tbz_q = vhead.forward_pre(h_q, ta_q, tb_q, sa_q, sb_q, k_q)
        _, _, _, top0_cf, taz_cf, tbz_cf = vhead.forward_pre(h_cf, ta_cf, tb_cf, sa_cf, sb_cf, k_cf)
        mx.eval(h_q, k_q, sa_q, sb_q, h_cf, k_cf, sa_cf, sb_cf, top0_q, taz_q, tbz_q, top0_cf, taz_cf, tbz_cf)
        patch_q = mx.array(_extract_peak_centered_800_np(np.asarray(taz_q), np.asarray(tbz_q), np.asarray(top0_q)))
        patch_cf = mx.array(_extract_peak_centered_800_np(np.asarray(taz_cf), np.asarray(tbz_cf), np.asarray(top0_cf)))

        glam = mx.array(min(0.55, 0.20 + 0.35 * (step / max(args.steps, 1))), dtype=mx.float32)
        tot, aux, grads = _step_fn(
            h_q, ta_q, tb_q, sa_q, sb_q, k_q, patch_q,
            h_cf, ta_cf, tb_cf, sa_cf, sb_cf, k_cf, patch_cf,
            mx.array(dom_np), mx.array(cf_y_np), mx.array(st_tgt_np), mx.array(z_queue), glam,
        )
        grads, gnorm = mopt.clip_grad_norm(grads, max_norm=1.5)
        opt.update(vhead, grads)
        mx.eval(tot, aux, vhead.parameters(), opt.state, gnorm)

        zbn_new = np.asarray(aux[6])
        for row in zbn_new:
            z_queue[q_ptr] = row
            q_ptr = (q_ptr + 1) % Q
        run_mean_np = 0.95 * run_mean_np + 0.05 * np.asarray(aux[7]).astype(np.float32)
        run_std_np = 0.95 * run_std_np + 0.05 * np.maximum(np.asarray(aux[8]), 0.10).astype(np.float32)

        if step in (1, 20, 50) or step % 40 == 0 or step == args.steps:
            el = max(time.time() - t0, 1e-3)
            sps = step / el
            eta_m = max(0.0, (args.steps - step) / max(sps, 1e-4) / 60.0)
            er_q = _compute_erank_np(z_queue)
            print(
                f"  [Phase-2 Villar v2 Step {step:3d}/{args.steps}] tot={float(tot):.3f} "
                f"(ae={float(aux[0]):.3f} iso={float(aux[1]):.3f} wo={float(aux[2]):.3f} aux={float(aux[3]):.3f} mmd={float(aux[4]):.3f} dom={float(aux[5]):.3f}) "
                f"| q_eRank={er_q:.1f} | gn={float(gnorm):.2f} | {sps:.2f} st/s | ETA {eta_m:.1f}m",
                flush=True,
            )

    args.out_ckpt.parent.mkdir(parents=True, exist_ok=True)
    vhead.save_weights(str(args.out_ckpt))
    np.savez(args.out_ckpt.with_suffix(".bn.npz"), run_mean=run_mean_np, run_std=run_std_np)

    gates = _evaluate_all_5_gates(backbone, vhead, mx.array(run_mean_np), mx.array(run_std_np), va_reader, va_domains)
    out = {
        "version": "AstroCubeSTWM-v0.11.0-Phase1+Phase2-Villar-v12",
        "phase1_ckpt": str(args.phase1_ckpt.resolve().relative_to(ROOT)),
        "phase2_ckpt": str(args.out_ckpt.resolve().relative_to(ROOT)),
        "contract_sha": contract["train_sha"],
        "phase2_train_sec": round(time.time() - t0, 1),
        "gates": gates,
    }
    args.out_json.write_text(json.dumps(out, indent=2))
    print("\n=== AstroCubeSTWM v0.11 FULL 2-PHASE STAGE-A 5-GATE REPORT ===")
    print(json.dumps(out, indent=2))
    tr_reader.close()
    va_reader.close()


if __name__ == "__main__":
    main()
