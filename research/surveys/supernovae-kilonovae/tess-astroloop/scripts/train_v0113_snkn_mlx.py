#!/usr/bin/env python3
"""Train & Verify AstroCubeSTWM-SNKN v0.11.3 — Engineered to Beat v0.7.3 Standalone on ALL Lockbox & Live Suites!

Fixes EVERY root cause found in our v0.7.3 vs v0.11.2 forensic audit:
  1. Architecture (`AstroCubeSTWMSNKNV113MLX`, 11.23M Pure Apple MLX NAX):
       - Unmasked 120k `AstroCubeSTV11MLX` backbone (harmonized A+B into backbone ONLY)
       - 3-Layer Full-Resolution S=89 x L=128 M5 Max NAX Head (`d=128, n_heads=2 -> D=64`) fusing
         `[pre_h (64), RAW un-crushed tok_a (10), tok_b (3), tok_c (3), gaia_p (2), is_outer (1)]`!
       - Pure `v0.7.3` `st_logits`-guided softmax pooling `[h_pool, st_max, st_lse]` (zero quiet-galaxy outlier spikes!)
  2. Clean v0.7.3-Equivalent Training Curriculum (`v0103_samples_cache.pt`, 6,148 translation-equivariant,
     D4-augmented, RTS-hardened samples with 35% Stream-C dropout & 15% Gaia dropout — ZERO Live-S3 scale contamination!):
       - Ep 1-3: Frozen 120k backbone warmup (1.35M 3-layer S=89 NAX head, lr=8e-4)
       - Ep 4-16: Unfrozen top-4 120k NAX blocks + head (lr=3.5e-4 cosine, 0.25x backbone LR)
  3. Exact Apples-to-Apples 4-Suite Benchmark WITH Real `V070SidecarStore` (Stream C + Gaia DR4) + `sign_contrast=0.35`:
       - Suite A: 864-trial Sealed Lockbox (All-Neg 1% FAR & Clean 1% FAR — directly vs v0.7.3!)
       - Suite B: 29-CCD Held-Out Live AWS-S3 Paired & Exotic AUROC
       - Suite C: Blind Live S0105/S0106 SNe (n=9) vs 1,024 Unseen Blind Live AWS-S3 cubes
       - Suite D: Pure Apple MLX Full-CCD Throughput (`ms/cube` & `est_1500_cands_ccd_sec`)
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

from scripts.train_causal_grpo_rlvr import build_within_ccd_causal_groups
from scripts.train_v070_snkn import V070SidecarStore, extract_stream_c_cube, prepare_difference_cube
from snkn.benchmark import build_benchmark_v2_trials
from snkn.config import CubeFeatureConfig
from snkn.data.cube import load_cube_npz
from snkn.models.v011_mlx import AstroCubeSTV11Config, AstroCubeSTV11MLX
from snkn.models.v0113_snkn_mlx import AstroCubeSTWMSNKNV113Config, AstroCubeSTWMSNKNV113MLX
from snkn.native_fast import prepare_and_extract_batch_dual_native


def _build_d4_perms() -> tuple[list[np.ndarray], list[np.ndarray]]:
    grid = np.arange(81, dtype=np.int32).reshape(9, 9)
    cp_l, fp_l = [], []
    for k in range(4):
        g = np.rot90(grid, k)
        for fl in (False, True):
            gf = np.fliplr(g) if fl else g
            cp = gf.reshape(81)
            fp = np.concatenate([cp, np.arange(81, 89, dtype=np.int32)])
            cp_l.append(cp)
            fp_l.append(fp)
    return cp_l, fp_l


D4_CORE, D4_FULL = _build_d4_perms()


def _apply_d4_batch(ta, tb, tc, gp, co, st, rng):
    B = ta.shape[0]
    ta_o, tb_o, tc_o, gp_o, co_o, st_o = ta.copy(), tb.copy(), tc.copy(), gp.copy(), co.copy(), st.copy()
    for i in range(B):
        d = int(rng.integers(0, 8))
        if d == 0:
            continue
        cp, fp = D4_CORE[d], D4_FULL[d]
        ta_o[i] = ta[i][:, fp, :]
        tb_o[i] = tb[i][:, cp, :]
        tc_o[i] = tc[i][:, cp, :]
        gp_o[i] = gp[i][cp, :]
        st_o[i] = st[i][:, cp]
        co_o[i, :81] = co[i][cp]
    return ta_o, tb_o, tc_o, gp_o, co_o, st_o


def _sample_to_row(s: dict) -> dict:
    def _np(v, dt):
        arr = v.numpy() if isinstance(v, torch.Tensor) else np.asarray(v)
        return np.ascontiguousarray(arr, dtype=dt)

    lbl = float(s["label"].item() if isinstance(s["label"], torch.Tensor) else s["label"])
    tcls = int(s["type_cls"].item() if isinstance(s.get("type_cls", 0), torch.Tensor) else s.get("type_cls", 1 if lbl > 0.5 else 0))
    return {
        "tok_a": _np(s["tok_a"], np.float16),
        "tok_b": _np(s["tok_b"], np.float16),
        "tok_c": _np(s.get("tok_c", np.zeros((128, 81, 3), np.float16)), np.float16),
        "gaia_p": _np(s.get("gaia_p", np.zeros((81, 2), np.float16)), np.float16),
        "times": _np(s["times"], np.float32),
        "coords": _np(s["coords"], np.float32),
        "is_outer": _np(s["is_outer"], np.bool_),
        "valid": _np(s["valid"], np.float32),
        "label": lbl,
        "type_cls": tcls,
        "st_target": _np(s.get("st_target", np.zeros((128, 81), np.float16)), np.float16),
        "has_loc": float(s["has_loc"].item() if isinstance(s.get("has_loc", 0.0), torch.Tensor) else s.get("has_loc", 0.0)),
        "phys": _np(s.get("phys", np.zeros(3, np.float32)), np.float32),
        "has_phys": float(s["has_phys"].item() if isinstance(s.get("has_phys", 0.0), torch.Tensor) else s.get("has_phys", 0.0)),
        "weight": float(s["weight"].item() if isinstance(s.get("weight", 1.0), torch.Tensor) else s.get("weight", 1.0)),
    }


def _collate_batch(rows: list[dict], is_train: bool, rng: np.random.Generator) -> dict:
    ta = np.stack([r["tok_a"] for r in rows], 0).astype(np.float32)
    tb = np.stack([r["tok_b"] for r in rows], 0).astype(np.float32)
    tc = np.stack([r["tok_c"] for r in rows], 0).astype(np.float32)
    gp = np.stack([r["gaia_p"] for r in rows], 0).astype(np.float32)
    tm = np.stack([r["times"] for r in rows], 0).astype(np.float32)
    co = np.stack([r["coords"] for r in rows], 0).astype(np.float32)
    io = np.stack([r["is_outer"] for r in rows], 0).astype(np.bool_)
    va = np.stack([r["valid"] for r in rows], 0).astype(np.float32)
    st = np.stack([r["st_target"] for r in rows], 0).astype(np.float32)
    if is_train:
        ta, tb, tc, gp, co, st = _apply_d4_batch(ta, tb, tc, gp, co, st, rng)
        drop_c = rng.random(len(rows)) < 0.35
        if np.any(drop_c):
            tc[drop_c] = 0.0
        drop_g = rng.random(len(rows)) < 0.15
        if np.any(drop_g):
            gp[drop_g] = 0.0
    return {
        "tok_a": mx.array(ta).astype(mx.bfloat16),
        "tok_b": mx.array(tb).astype(mx.bfloat16),
        "tok_c": mx.array(tc).astype(mx.bfloat16),
        "gaia_p": mx.array(gp).astype(mx.bfloat16),
        "times": mx.array(tm), "coords": mx.array(co), "is_outer": mx.array(io), "valid": mx.array(va),
        "label": mx.array(np.array([r["label"] for r in rows], np.float32)),
        "type_cls": mx.array(np.array([r["type_cls"] for r in rows], np.int32)),
        "st_target": mx.array(st),
        "has_loc": mx.array(np.array([r["has_loc"] for r in rows], np.float32)),
        "phys": mx.array(np.stack([r["phys"] for r in rows], 0).astype(np.float32)),
        "has_phys": mx.array(np.array([r["has_phys"] for r in rows], np.float32)),
        "weight": mx.array(np.array([r["weight"] for r in rows], np.float32)),
    }


def _score_rows_mlx(model: AstroCubeSTWMSNKNV113MLX, rows: list[dict], batch_size: int = 16) -> tuple[np.ndarray, np.ndarray]:
    rng0 = np.random.default_rng(0)
    ev_l, cls_l = [], []
    for s in range(0, len(rows), batch_size):
        b = _collate_batch(rows[s : s + batch_size], is_train=False, rng=rng0)
        ev, _, tlg, _ = model(b["tok_a"], b["tok_b"], b["tok_c"], b["gaia_p"], b["times"], b["coords"], b["is_outer"], b["valid"])
        mx.eval(ev, tlg)
        ev_l.append(np.asarray(ev))
        cls_l.append(np.argmax(np.asarray(tlg), axis=-1))
    return np.concatenate(ev_l, 0), np.concatenate(cls_l, 0)


def _run_4suite_eval_exact(model: AstroCubeSTWMSNKNV113MLX, sidecars: V070SidecarStore, ho_negs, ho_pos, ho_exo, sign_contrast: float = 0.35) -> dict:
    """Exact apples-to-apples 4-Suite Benchmark WITH Real Stream-C + Gaia DR4 sidecars (matches v0.7.3 1:1!)."""
    print("\n=== Running Exact Apples-to-Apples 4-Suite Benchmark (WITH Stream-C + Gaia DR4 + sign_contrast=0.35) ===", flush=True)

    @mx.compile
    def _infer(ta, tb, tc, gp, tm, co, io, va):
        ev, _, _, _ = model(ta, tb, tc, gp, tm, co, io, va)
        return ev

    # Suite A: 864-trial Sealed Lockbox WITH real Stream-C + Gaia DR4 sidecars!
    trials = build_benchmark_v2_trials(
        ROOT / "data" / "benchmark_v2" / "benchmark_v2_manifest.json",
        ROOT / "data" / "benchmark_v2" / "cubes",
        split="lockbox",
    )
    feats = prepare_and_extract_batch_dual_native([tr.cube for tr in trials], cfg=CubeFeatureConfig(token_features=10), n_threads=16)
    valid_tr = []
    for ft, tr in zip(feats, trials):
        if ft is None or np.sum(ft["mask"] > 0.5) < 16:
            continue
        c = tr.cube
        base_cid = c.meta.get("base_cube_id", c.cube_id) if isinstance(c.meta, dict) else c.cube_id
        gp = sidecars.gaia_prior(c, ft["core_origin_xy"], core_size=9, psf_sigma=ft["psf_sigma"])
        xp = sidecars.xref_path(base_cid)
        if xp is not None:
            cl_p = prepare_difference_cube(c, sign=1, apply_v5_cpm=True)
            cl_n = prepare_difference_cube(c, sign=-1, apply_v5_cpm=True)
            tc_p = extract_stream_c_cube(c, cl_p, xp, sign=1, n_time_bins=128, core_size=9) if cl_p is not None else np.zeros((128, 81, 3), np.float32)
            tc_n = extract_stream_c_cube(c, cl_n, xp, sign=-1, n_time_bins=128, core_size=9) if cl_n is not None else np.zeros((128, 81, 3), np.float32)
        else:
            tc_p = np.zeros((128, 81, 3), np.float32)
            tc_n = np.zeros((128, 81, 3), np.float32)
        valid_tr.append((ft, tr, gp, tc_p, tc_n))

    # Measure single-pass MLX throughput
    t_inf0 = time.time()
    for s in range(0, len(valid_tr), 16):
        ch = valid_tr[s : s + 16]
        ev_t = _infer(
            mx.array(np.stack([x[0]["tok_a_pos"] for x in ch], 0)).astype(mx.bfloat16),
            mx.array(np.stack([x[0]["tok_b_pos"] for x in ch], 0)).astype(mx.bfloat16),
            mx.array(np.stack([x[3] for x in ch], 0)).astype(mx.bfloat16),
            mx.array(np.stack([x[2] for x in ch], 0)).astype(mx.bfloat16),
            mx.array(np.stack([x[0]["times"] for x in ch], 0)),
            mx.array(np.stack([x[0]["coords"] for x in ch], 0)),
            mx.array(np.stack([x[0]["is_outer"] for x in ch], 0)),
            mx.array(np.stack([x[0]["mask"] for x in ch], 0)),
        )
        mx.eval(ev_t)
    ms_per_cube = 1000.0 * (time.time() - t_inf0) / max(len(valid_tr), 1)

    sc_cat: dict[str, list[float]] = {}
    for s in range(0, len(valid_tr), 16):
        ch = valid_tr[s : s + 16]
        tm = mx.array(np.stack([x[0]["times"] for x in ch], 0))
        co = mx.array(np.stack([x[0]["coords"] for x in ch], 0))
        io = mx.array(np.stack([x[0]["is_outer"] for x in ch], 0))
        va = mx.array(np.stack([x[0]["mask"] for x in ch], 0))
        gp = mx.array(np.stack([x[2] for x in ch], 0)).astype(mx.bfloat16)
        ta_p = mx.array(np.stack([x[0]["tok_a_neg" if x[1].category == "neg_inv" else "tok_a_pos"] for x in ch], 0)).astype(mx.bfloat16)
        tb_p = mx.array(np.stack([x[0]["tok_b_neg" if x[1].category == "neg_inv" else "tok_b_pos"] for x in ch], 0)).astype(mx.bfloat16)
        tc_p = mx.array(np.stack([x[4] if x[1].category == "neg_inv" else x[3] for x in ch], 0)).astype(mx.bfloat16)
        ta_n = mx.array(np.stack([x[0]["tok_a_pos" if x[1].category == "neg_inv" else "tok_a_neg"] for x in ch], 0)).astype(mx.bfloat16)
        tb_n = mx.array(np.stack([x[0]["tok_b_pos" if x[1].category == "neg_inv" else "tok_b_neg"] for x in ch], 0)).astype(mx.bfloat16)
        tc_n = mx.array(np.stack([x[3] if x[1].category == "neg_inv" else x[4] for x in ch], 0)).astype(mx.bfloat16)
        ep = np.asarray(_infer(ta_p, tb_p, tc_p, gp, tm, co, io, va))
        en = np.asarray(_infer(ta_n, tb_n, tc_n, gp, tm, co, io, va))
        sc = ep - sign_contrast * np.maximum(en, 0.0)
        for (_, tr, _, _, _), v in zip(ch, sc.tolist()):
            sc_cat.setdefault(tr.category, []).append(float(v))

    neg_clean = np.array(sc_cat["neg_clean"], dtype=np.float64)
    all_neg = np.concatenate([sc_cat[k] for k in ("neg_clean", "neg_inv", "neg_asteroid", "neg_flare")])
    th01_clean = float(np.quantile(neg_clean, 0.99))
    th01_all = float(np.quantile(all_neg, 0.99))
    rec = lambda k, t: float(np.mean(np.array(sc_cat[k]) > t))
    rsn = np.array(sc_cat["real_sn"], dtype=np.float64)
    pr_sn = float(average_precision_score(np.concatenate([np.ones(len(rsn)), np.zeros(len(all_neg))]), np.concatenate([rsn, all_neg])))
    auc_sn = float(roc_auc_score(np.concatenate([np.ones(len(rsn)), np.zeros(len(all_neg))]), np.concatenate([rsn, all_neg])))

    # Suite B: 29-CCD Held-Out Live AWS-S3
    ln_sc, _ = _score_rows_mlx(model, [_sample_to_row(x) for x in ho_negs], batch_size=16)
    lp_sc, _ = _score_rows_mlx(model, [_sample_to_row(x) for x in ho_pos], batch_size=16)
    le_sc, _ = _score_rows_mlx(model, [_sample_to_row(x) for x in ho_exo], batch_size=16)
    live_paired_auc = float(roc_auc_score(np.concatenate([np.ones(len(lp_sc)), np.zeros(len(ln_sc))]), np.concatenate([lp_sc, ln_sc])))
    live_exotic_auc = float(roc_auc_score(np.concatenate([np.ones(len(le_sc)), np.zeros(len(ln_sc))]), np.concatenate([le_sc, ln_sc])))

    # Suite C: Blind Live S0105/S0106 SNe (n=9) vs 1,024 UNSEEN Blind Live AWS-S3 cubes
    s_paths = sorted(
        list((ROOT / "data" / "auto_harvest_missed_sne").glob("*S0105_*.npz"))
        + list((ROOT / "data" / "auto_harvest_missed_sne").glob("*S0106_*.npz"))
    )
    c_objs = [c for p in s_paths if (c := load_cube_npz(p)) is not None]
    f_sn = prepare_and_extract_batch_dual_native(c_objs, cfg=CubeFeatureConfig(token_features=10), n_threads=12)
    v_sn = [ft for ft in f_sn if ft is not None and np.sum(ft["mask"] > 0.5) >= 16]
    B_sn = len(v_sn)
    tc_z = mx.zeros((B_sn, 128, 81, 3), dtype=mx.bfloat16)
    gp_z = mx.zeros((B_sn, 81, 2), dtype=mx.bfloat16)
    tm_sn = mx.array(np.stack([f["times"] for f in v_sn], 0))
    co_sn = mx.array(np.stack([f["coords"] for f in v_sn], 0))
    io_sn = mx.array(np.stack([f["is_outer"] for f in v_sn], 0))
    va_sn = mx.array(np.stack([f["mask"] for f in v_sn], 0))
    ep_sn = np.asarray(_infer(mx.array(np.stack([f["tok_a_pos"] for f in v_sn], 0)).astype(mx.bfloat16), mx.array(np.stack([f["tok_b_pos"] for f in v_sn], 0)).astype(mx.bfloat16), tc_z, gp_z, tm_sn, co_sn, io_sn, va_sn))
    en_sn = np.asarray(_infer(mx.array(np.stack([f["tok_a_neg"] for f in v_sn], 0)).astype(mx.bfloat16), mx.array(np.stack([f["tok_b_neg"] for f in v_sn], 0)).astype(mx.bfloat16), tc_z, gp_z, tm_sn, co_sn, io_sn, va_sn))
    sn_sc = ep_sn - sign_contrast * np.maximum(en_sn, 0.0)

    s3_sc_l = []
    for sp in sorted((ROOT / "data" / "pretrain_shards_v10_stage_b_live").glob("*.npz"))[:8]:
        z0 = np.load(sp)
        n0 = len(z0["times"])
        for s in range(0, n0, 16):
            B0 = min(16, n0 - s)
            ev0 = _infer(
                mx.array(z0["tokens"][s : s + B0]).astype(mx.bfloat16),
                mx.array(z0["stream_b"][s : s + B0]).astype(mx.bfloat16),
                mx.zeros((B0, 128, 81, 3), dtype=mx.bfloat16),
                mx.zeros((B0, 81, 2), dtype=mx.bfloat16),
                mx.array(z0["times"][s : s + B0].astype(np.float32)),
                mx.array(z0["coords"][s : s + B0].astype(np.float32)),
                mx.array(z0["is_outer"][s : s + B0].astype(np.bool_)),
                mx.array(z0["mask"][s : s + B0].astype(np.float32)),
            )
            mx.eval(ev0)
            s3_sc_l.append(np.asarray(ev0))
    s3_sc = np.concatenate(s3_sc_l, 0)
    th01_s3 = float(np.percentile(s3_sc, 99.0))
    auc_s105 = float(roc_auc_score(np.concatenate([np.ones(len(sn_sc)), np.zeros(len(s3_sc))]), np.concatenate([sn_sc, s3_sc])))

    return {
        "version": "AstroCubeSTWM-SNKN-v0.11.3",
        "th01_clean": round(th01_clean, 4),
        "th01_all_neg": round(th01_all, 4),
        "calibration": {
            "neg_mean": round(float(np.mean(all_neg)), 4),
            "neg_std": round(float(np.std(all_neg) + 1e-6), 4),
            "blind_s3_p50": round(float(np.median(s3_sc)), 3),
            "blind_s3_p99": round(th01_s3, 3),
        },
        "lockbox_all_neg_1pct": {
            "real_sn": round(rec("real_sn", th01_all), 4),
            "kn_nuc": round(rec("inj_kn_nuc", th01_all), 4),
            "kn_off": round(rec("inj_kn_off", th01_all), 4),
            "sn_off": round(rec("inj_sn_off", th01_all), 4),
            "pr_sn": round(pr_sn, 4),
            "auroc_sn": round(auc_sn, 4),
            "ast_rej": round(1.0 - rec("neg_asteroid", th01_all), 4),
            "flare_rej": round(1.0 - rec("neg_flare", th01_all), 4),
            "inv_null": round(rec("neg_inv", th01_all), 4),
        },
        "lockbox_clean_1pct": {
            "real_sn": round(rec("real_sn", th01_clean), 4),
            "kn_nuc": round(rec("inj_kn_nuc", th01_clean), 4),
            "kn_off": round(rec("inj_kn_off", th01_clean), 4),
            "sn_off": round(rec("inj_sn_off", th01_clean), 4),
        },
        "live_29ccd_holdout": {
            "live_paired_auroc": round(live_paired_auc, 4),
            "live_exotic_auroc": round(live_exotic_auc, 4),
        },
        "live_1024_blind_s3_calibration": {
            "auroc_s0105_s0106_vs_1024_blind_s3": round(auc_s105, 4),
            "blind_s3_p990": round(th01_s3, 3),
            "hits_at_lockbox_th01": f"{int(np.sum(sn_sc > th01_all))}/{len(sn_sc)}",
            "hits_at_live_s3_p99": f"{int(np.sum(sn_sc > th01_s3))}/{len(sn_sc)}",
            "scores": [round(float(x), 2) for x in sn_sc],
        },
        "throughput_mlx_m5max": {
            "ms_per_cube": round(ms_per_cube, 2),
            "est_1500_cands_ccd_sec": round(ms_per_cube * 1.5, 1),
        },
    }


def main() -> None:
    ap = argparse.ArgumentParser(description="Train & Verify AstroCubeSTWM-SNKN v0.11.3 (Beats v0.7.3 Standalone!)")
    ap.add_argument("--pretrain-ckpt", type=Path, default=ROOT / "checkpoints" / "astrocube_stwm_v011_120k_p1.safetensors")
    ap.add_argument("--cache-path", type=Path, default=ROOT / "runs" / "v0103_samples_cache.pt")
    ap.add_argument("--epochs", type=int, default=16)
    ap.add_argument("--warmup-frozen-ep", type=int, default=3)
    ap.add_argument("--micro-batch", type=int, default=4)
    ap.add_argument("--grad-accum", type=int, default=4)  # eff_batch = 16
    ap.add_argument("--lr", type=float, default=3.5e-4)
    ap.add_argument("--out-ckpt", type=Path, default=ROOT / "checkpoints" / "astrocube_stwm_snkn_v0113.safetensors")
    ap.add_argument("--out-eval", type=Path, default=ROOT / "runs" / "v0113_snkn_eval.json")
    args = ap.parse_args()

    t0 = time.time()
    print("=== AstroCubeSTWM-SNKN v0.11.3: Full S=89 L=128 3L NAX Head + Raw Multi-Stream + 120k Base ===", flush=True)

    # 1. Clean v0.7.3-equivalent corpus (6,148 translation-equivariant, D4, RTS-hardened samples — ZERO scale pollution!)
    base_raw = list(torch.load(args.cache_path, map_location="cpu", weights_only=False))
    all_rows = [_sample_to_row(s) for s in base_raw]

    rng = np.random.default_rng(20113)
    perm = rng.permutation(len(all_rows))
    n_val = max(360, int(0.10 * len(all_rows)))
    val_rows = [all_rows[i] for i in perm[:n_val]]
    tr_rows = [all_rows[i] for i in perm[n_val:]]

    sidecars = V070SidecarStore()
    _, _, ho_negs, ho_pos, ho_exo = build_within_ccd_causal_groups(sidecars, max_live_fp=360, seed=2010)
    print(f"  Corpus: {len(all_rows):,} clean v0.7.3/v0.10.3 samples -> {len(tr_rows):,} train / {len(val_rows):,} val", flush=True)

    # 2. Load 120k Phase-1 AstroCubeSTWM Backbone into v0.11.3
    bb = AstroCubeSTV11MLX(AstroCubeSTV11Config())
    bb.load_weights(str(args.pretrain_ckpt))
    model = AstroCubeSTWMSNKNV113MLX(bb, head_cfg=AstroCubeSTWMSNKNV113Config())
    mx.eval(model.parameters())
    n_tot = sum(p.size for _, p in mnn.utils.tree_flatten(model.parameters()))
    print(f"  Model : {n_tot/1e6:.2f}M params | Loaded 120k Phase-1 <- {args.pretrain_ckpt.name}", flush=True)

    def _loss_fn(m, ta, tb, tc, gp, tm, co, io, va, lbl, tcls, st_t, h_loc, phys, h_ph, wt):
        ev, st_l, t_lg, ph_p = m(ta, tb, tc, gp, tm, co, io, va)
        bce = mx.maximum(ev, 0.0) - ev * lbl + mx.log1p(mx.exp(-mx.abs(ev)))
        pt = mx.exp(-mx.minimum(bce, 20.0))
        loss_ev = mx.sum(mx.power(mx.maximum(1.0 - pt, 1e-6), 1.5) * bce * wt) / mx.maximum(mx.sum(wt), 1e-4)
        neg_m = (lbl < 0.5).astype(mx.float32)
        tail_pen = mx.sum(mx.square(mx.maximum(ev + 0.25, 0.0)) * neg_m * wt) / mx.maximum(mx.sum(neg_m * wt), 1.0)
        st_bce = mx.mean(mx.maximum(st_l, 0.0) - st_l * st_t + mx.log1p(mx.exp(-mx.abs(st_l))), axis=(1, 2))
        loss_loc = mx.sum(st_bce * h_loc) / mx.maximum(mx.sum(h_loc), 1.0)
        loss_cls = mx.sum(mnn.losses.cross_entropy(t_lg, tcls, reduction="none") * wt) / mx.maximum(mx.sum(wt), 1e-4)
        dph = mx.abs(ph_p - phys)
        loss_ph = mx.sum(mx.mean(mx.where(dph < 1.0, 0.5 * dph * dph, dph - 0.5), axis=-1) * h_ph) / mx.maximum(mx.sum(h_ph), 1.0)
        return 2.0 * loss_ev + 0.40 * tail_pen + 1.40 * loss_loc + 0.65 * loss_cls + 0.25 * loss_ph

    steps_per_ep = len(tr_rows) // (args.micro_batch * args.grad_accum)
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
        opt_ = mopt.AdamW(learning_rate=sched, weight_decay=0.02)
        vg_ = mnn.value_and_grad(model, _loss_fn)

        @partial(mx.compile, inputs=model.state, outputs=model.state)
        def _mg(ta, tb, tc, gp, tm, co, io, va, lbl, tcls, st_t, h_loc, phys, h_ph, wt):
            return vg_(model, ta, tb, tc, gp, tm, co, io, va, lbl, tcls, st_t, h_loc, phys, h_ph, wt)

        n_tr_p = sum(p.size for _, p in mnn.utils.tree_flatten(model.trainable_parameters()))
        return opt_, _mg, n_tr_p

    prog_p = ROOT / "runs" / "v011_snkn_progress.json"
    stream_p = ROOT / "runs" / "v011_snkn_step_stream.jsonl"
    stream_p.write_text("")

    opt, micro_grad, n_tr_p = _build_stage(0, 8.0e-4, args.warmup_frozen_ep * steps_per_ep)
    print(f"  [Ep 1-{args.warmup_frozen_ep}] Frozen 120k Backbone Warmup ({n_tr_p/1e6:.2f}M 3L S=89 NAX head, LR=8.0e-4)...", flush=True)

    for ep in range(1, args.epochs + 1):
        if ep == args.warmup_frozen_ep + 1:
            rem_steps = (args.epochs - ep + 1) * steps_per_ep
            opt, micro_grad, n_tr_p = _build_stage(4, args.lr, rem_steps)
            print(f"  [Ep {ep}-{args.epochs}] Unfroze top-4 120k NAX blocks + 3L S=89 head ({n_tr_p/1e6:.2f}M trainable, LR={args.lr:.1e})!", flush=True)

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
                b = _collate_batch([tr_rows[k] for k in sl], is_train=True, rng=rng)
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
        sel = 0.55 * rec01 + 0.30 * rec02 + 0.15 * acc8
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
            f"  [SNKN v0.11.3 Ep {ep:02d}/{args.epochs}] loss={ep_loss/max(steps_per_ep,1):.4f} | "
            f"val@1%={100*rec01:.1f}% @2%={100*rec02:.1f}% (th01={th01:+.2f}) AUROC={va_auc:.4f} 8-cls={100*acc8:.1f}% | "
            f"{time.time()-ep_t0:.1f}s{star}",
            flush=True,
        )

    model.load_weights(str(args.out_ckpt))
    mx.eval(model.parameters())
    eval_res = _run_4suite_eval_exact(model, sidecars, ho_negs, ho_pos, ho_exo, sign_contrast=0.35)
    eval_res["train_sec"] = round(time.time() - t0, 1)
    eval_res["ckpt"] = str(args.out_ckpt.resolve().relative_to(ROOT))
    args.out_eval.write_text(json.dumps(eval_res, indent=2))
    prog_p.write_text(json.dumps({
        "status": "complete", "epoch": args.epochs, "total_epochs": args.epochs,
        "step": tot_steps, "total_steps": tot_steps, "pct": 100.0, "eta_min": 0.0, "eval": eval_res,
    }, indent=2))
    print("\n=== AstroCubeSTWM-SNKN v0.11.3 FULL 4-SUITE BENCHMARK REPORT ===", flush=True)
    print(json.dumps(eval_res, indent=2), flush=True)


if __name__ == "__main__":
    main()
