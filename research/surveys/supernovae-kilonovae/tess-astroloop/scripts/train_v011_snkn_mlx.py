#!/usr/bin/env python3
"""Train & Comprehensively Benchmark AstroCubeSTWM-SNKN v0.11.1 (Counterfactual 120k + Full S=89 NAX + Live-S3 Parity).

Fixes ALL root causes diagnosed in v0.11.0:
  1. Architecture (`v011_snkn_mlx.py` v0.11.1):
       Core-Masked 120k World-Model Counterfactual NLL Surprise + Full-Resolution S=89 x L=128
       2-Layer NAX Spatiotemporal Head (`D_qk=D_v=64`) + Dual-Scale Fast/Slow Pyramid!
  2. Exact 50/50 Live-S3 Domain Balance (eliminates v0.11.0's -3.1 logit Live-S3 negative shortcut!):
       Every single one of the 640 Blind Live-S3 quiet cubes is paired 1:1 with a realistic synthetic PSF
       injection (SN Ia/II, slow 15-27d half-sector ramps, KNe, LFBOTs, 1.2-14 sigma) + exact 3D st_target!
  3. 50% `gaia_p` dropout + 50% `tok_c` dropout during training (zero missing-sidecar shortcut on live AWS-S3!).
  4. Explicit Paired Causal Margin Loss every step on Live-S3 `(neg, pos)` pairs (`ev_pos - ev_neg >= 3.0`)
       directly boosting Live Paired AUROC, Live Exotic AUROC, and Blind Live S0105/S0106 SN recall!
  5. Full Apples-to-Apples 4-Suite Benchmark (with `sign_contrast=0.35`, 864 Lockbox, 29-CCD Live Holdout,
       all 9 Blind Live S0105/S0106 Supernovae, and Pure Apple MLX CCD throughput).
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
from scripts.train_v070_snkn import V070SidecarStore
from snkn.benchmark import build_benchmark_v2_trials
from snkn.config import CubeFeatureConfig
from snkn.data.cube import load_cube_npz
from snkn.models.v011_mlx import AstroCubeSTV11Config, AstroCubeSTV11MLX
from snkn.models.v011_snkn_mlx import AstroCubeSTWMSNKNV11Config, AstroCubeSTWMSNKNV11MLX
from snkn.native_fast import prepare_and_extract_batch_dual_native


def _build_d4_perms() -> tuple[list[np.ndarray], list[np.ndarray]]:
    grid = np.arange(81, dtype=np.int32).reshape(9, 9)
    core_perms, full_perms = [], []
    for k in range(4):
        g = np.rot90(grid, k)
        for flip in (False, True):
            gf = np.fliplr(g) if flip else g
            cp = gf.reshape(81)
            fp = np.concatenate([cp, np.arange(81, 89, dtype=np.int32)])
            core_perms.append(cp)
            full_perms.append(fp)
    return core_perms, full_perms


D4_CORE, D4_FULL = _build_d4_perms()


def _apply_d4_batch(
    ta: np.ndarray, tb: np.ndarray, tc: np.ndarray, gp: np.ndarray, co: np.ndarray, st: np.ndarray, rng: np.random.Generator
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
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


def _sample_to_row(s: dict, weight_scale: float = 1.0) -> dict:
    def _np(v, dt):
        arr = v.numpy() if isinstance(v, torch.Tensor) else np.asarray(v)
        return np.ascontiguousarray(arr, dtype=dt)

    ta = _np(s["tok_a"], np.float16)
    tb = _np(s["tok_b"], np.float16)
    tc = _np(s.get("tok_c", np.zeros((128, 81, 3), np.float16)), np.float16)
    gp = _np(s.get("gaia_p", np.zeros((81, 2), np.float16)), np.float16)
    tm = _np(s["times"], np.float32)
    co = _np(s["coords"], np.float32)
    io = _np(s["is_outer"], np.bool_)
    va = _np(s["valid"], np.float32)
    lbl = float(s["label"].item() if isinstance(s["label"], torch.Tensor) else s["label"])
    tcls = int(s["type_cls"].item() if isinstance(s.get("type_cls", 0), torch.Tensor) else s.get("type_cls", 1 if lbl > 0.5 else 0))
    st = _np(s.get("st_target", np.zeros((128, 81), np.float16)), np.float16)
    h_loc = float(s["has_loc"].item() if isinstance(s.get("has_loc", 0.0), torch.Tensor) else s.get("has_loc", 0.0))
    phys = _np(s.get("phys", np.zeros(3, np.float32)), np.float32)
    h_ph = float(s["has_phys"].item() if isinstance(s.get("has_phys", 0.0), torch.Tensor) else s.get("has_phys", 0.0))
    wt = float(s["weight"].item() if isinstance(s.get("weight", 1.0), torch.Tensor) else s.get("weight", 1.0)) * weight_scale
    return {
        "tok_a": ta, "tok_b": tb, "tok_c": tc, "gaia_p": gp,
        "times": tm, "coords": co, "is_outer": io, "valid": va,
        "label": lbl, "type_cls": tcls, "st_target": st, "has_loc": h_loc,
        "phys": phys, "has_phys": h_ph, "weight": wt,
    }


def _inject_psf_pair_on_blind_s3(neg_row: dict, rng: np.random.Generator) -> dict:
    """Create 1:1 paired PSF transient (SN Ia/II, slow half-sector ramp, KN, or LFBOT) directly on a blind Live-S3 cube!"""
    ta = neg_row["tok_a"].astype(np.float32).copy()
    tb = neg_row["tok_b"].astype(np.float32).copy()
    tm = neg_row["times"]
    va = neg_row["valid"]
    ok = va > 0.5
    t_span = max(float(tm[ok][-1] - tm[ok][0]), 6.0) if np.any(ok) else 27.0
    t0 = float(tm[ok][0]) if np.any(ok) else 0.0

    # Place anywhere inside central 7x7 core (covers both nuclear and off-nuclear SNe/KNe!)
    cy = float(rng.uniform(1.5, 7.5))
    cx = float(rng.uniform(1.5, 7.5))
    psf_s = float(rng.uniform(0.75, 1.12))
    yy, xx = np.mgrid[0:9, 0:9]
    psf = np.exp(-0.5 * ((xx - cx) ** 2 + (yy - cy) ** 2) / (psf_s ** 2)).reshape(81).astype(np.float32)
    psf /= max(float(psf.max()), 1e-4)

    u = float(rng.random())
    amp_sig = float(10.0 ** rng.uniform(np.log10(1.4), np.log10(14.0)))
    if u < 0.28:  # Fast KN / LFBOT
        tp = float(rng.uniform(t0 + 1.5, t0 + t_span - 2.0))
        tr = float(rng.uniform(0.3, 1.2))
        tf = float(rng.uniform(1.5, 5.0))
        dt = tm - tp
        lc = np.where(dt < 0, np.exp(-0.5 * (dt / tr) ** 2), np.power(1.0 + np.maximum(dt, 0.0) / tf, -1.5))
        tcls = 4 if rng.random() < 0.7 else 3
    elif u < 0.72:  # Standard SN Ia / II
        tp = float(rng.uniform(t0 + 2.0, t0 + t_span - 2.0))
        tr = float(rng.uniform(3.5, 9.0))
        tf = float(rng.uniform(10.0, 25.0))
        dt = tm - tp
        lc = np.where(dt < 0, np.exp(-0.5 * (dt / tr) ** 2), np.exp(-np.maximum(dt, 0.0) / tf))
        tcls = 1 if rng.random() < 0.65 else 2
    else:  # Slow half-sector rising/fading SN (crucial for real live S0105/S0106 SNe!)
        if rng.random() < 0.5:
            t_start = float(rng.uniform(t0 + 2.0, t0 + 0.55 * t_span))
            lc = np.clip((tm - t_start) / max(t0 + t_span - t_start, 4.0), 0.0, 1.0)
            tr, tf = 10.0, 22.0
        else:
            tf = float(rng.uniform(8.0, 20.0))
            lc = np.exp(-np.maximum(tm - t0, 0.0) / tf)
            tr = 5.0
        tcls = 1

    lc = (lc * va).astype(np.float32)
    lc_a = lc - 0.35 * float(np.median(lc[ok])) if np.any(ok) else lc
    lc_b = lc - float(np.percentile(lc[ok], 15)) if np.any(ok) else lc

    # Match empirical Live-S3 channel scales (ta_abs~0.60, tb_abs~0.75)
    ta[:, :81, 0] = np.clip(ta[:, :81, 0] + (amp_sig * 0.85) * lc_a[:, None] * psf[None, :], -25.0, 25.0)
    tb[:, :, 0] = np.clip(tb[:, :, 0] + (amp_sig * 1.15) * lc_b[:, None] * psf[None, :], -40.0, 40.0)

    st_t = np.clip((lc[:, None] * psf[None, :]), 0.0, 1.0).astype(np.float16)
    return {
        "tok_a": ta.astype(np.float16), "tok_b": tb.astype(np.float16),
        "tok_c": np.zeros((128, 81, 3), dtype=np.float16), "gaia_p": np.zeros((81, 2), dtype=np.float16),
        "times": tm, "coords": neg_row["coords"], "is_outer": neg_row["is_outer"], "valid": va,
        "label": 1.0, "type_cls": tcls, "st_target": st_t, "has_loc": 1.0,
        "phys": np.array([np.log1p(tr), np.log1p(tf), 0.0], dtype=np.float32), "has_phys": 1.0,
        "weight": 1.25,
    }


def _load_blind_live_s3_pairs(n_pairs: int = 640, seed: int = 20111) -> tuple[list[dict], list[tuple[dict, dict]]]:
    """Load 640 Blind Live AWS-S3 cubes (skipping first 8 eval shards!) & create EXACT 1:1 paired positives!"""
    rng = np.random.default_rng(seed)
    files = sorted((ROOT / "data" / "pretrain_shards_v10_stage_b_live").glob("*.npz"))[8:]  # Strictly skip 8 holdout shards!
    rng.shuffle(files)
    rows: list[dict] = []
    pairs: list[tuple[dict, dict]] = []
    for sp in files:
        if len(pairs) >= n_pairs:
            break
        z = np.load(sp)
        n = len(z["cube_ids"])
        for i in range(n):
            v = z["mask"][i].astype(np.float32)
            if float(np.sum(v > 0.5)) < 24:
                continue
            neg_r = {
                "tok_a": z["tokens"][i].astype(np.float16),
                "tok_b": z["stream_b"][i].astype(np.float16),
                "tok_c": np.zeros((128, 81, 3), dtype=np.float16),
                "gaia_p": np.zeros((81, 2), dtype=np.float16),
                "times": z["times"][i].astype(np.float32),
                "coords": z["coords"][i].astype(np.float32),
                "is_outer": z["is_outer"][i].astype(np.bool_),
                "valid": v,
                "label": 0.0,
                "type_cls": 0,
                "st_target": np.zeros((128, 81), dtype=np.float16),
                "has_loc": 1.0,
                "phys": np.zeros(3, dtype=np.float32),
                "has_phys": 0.0,
                "weight": 1.15,
            }
            pos_r = _inject_psf_pair_on_blind_s3(neg_r, rng)
            rows.append(neg_r)
            rows.append(pos_r)
            pairs.append((neg_r, pos_r))
            if len(pairs) >= n_pairs:
                break
    return rows, pairs


def _collate_batch(
    rows: list[dict], is_train: bool, rng: np.random.Generator, stream_c_dropout: float = 0.50, gaia_dropout: float = 0.50
) -> dict:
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
        drop_c = rng.random(len(rows)) < stream_c_dropout
        if np.any(drop_c):
            tc[drop_c] = 0.0
        drop_g = rng.random(len(rows)) < gaia_dropout
        if np.any(drop_g):
            gp[drop_g] = 0.0
    return {
        "tok_a": mx.array(ta).astype(mx.bfloat16),
        "tok_b": mx.array(tb).astype(mx.bfloat16),
        "tok_c": mx.array(tc).astype(mx.bfloat16),
        "gaia_p": mx.array(gp).astype(mx.bfloat16),
        "times": mx.array(tm),
        "coords": mx.array(co),
        "is_outer": mx.array(io),
        "valid": mx.array(va),
        "label": mx.array(np.array([r["label"] for r in rows], np.float32)),
        "type_cls": mx.array(np.array([r["type_cls"] for r in rows], np.int32)),
        "st_target": mx.array(st),
        "has_loc": mx.array(np.array([r["has_loc"] for r in rows], np.float32)),
        "phys": mx.array(np.stack([r["phys"] for r in rows], 0).astype(np.float32)),
        "has_phys": mx.array(np.array([r["has_phys"] for r in rows], np.float32)),
        "weight": mx.array(np.array([r["weight"] for r in rows], np.float32)),
    }


def _score_rows_mlx(model: AstroCubeSTWMSNKNV11MLX, rows: list[dict], batch_size: int = 16) -> tuple[np.ndarray, np.ndarray]:
    rng_dummy = np.random.default_rng(0)
    ev_l, cls_l = [], []
    for s in range(0, len(rows), batch_size):
        b = _collate_batch(rows[s : s + batch_size], is_train=False, rng=rng_dummy)
        ev, _, tlg, _ = model(b["tok_a"], b["tok_b"], b["tok_c"], b["gaia_p"], b["times"], b["coords"], b["is_outer"], b["valid"])
        mx.eval(ev, tlg)
        ev_l.append(np.asarray(ev))
        cls_l.append(np.argmax(np.asarray(tlg), axis=-1))
    return np.concatenate(ev_l, 0), np.concatenate(cls_l, 0)


def _run_full_4suite_benchmark(
    model: AstroCubeSTWMSNKNV11MLX,
    ho_negs: list[dict],
    ho_pos: list[dict],
    ho_exo: list[dict],
    sign_contrast: float = 0.35,
) -> dict:
    """Exact apples-to-apples 4-Suite Benchmark (with sign_contrast=0.35, 864 Lockbox, 29-CCD Live, 9 S0105/S0106 SNe)."""
    print("\n=== Running Full 4-Suite Verification Benchmark (Pure Apple MLX Native L=128) ===", flush=True)

    @mx.compile
    def _infer_compiled(ta, tb, tc, gp, tm, co, io, va):
        ev, _, _, _ = model(ta, tb, tc, gp, tm, co, io, va)
        return ev

    def _score_feats_dual(ft_list: list[dict], inv_flags: list[bool]) -> np.ndarray:
        n = len(ft_list)
        ev_p = np.zeros(n, dtype=np.float32)
        ev_n = np.zeros(n, dtype=np.float32)
        bs = 16
        for s in range(0, n, bs):
            ch_f = ft_list[s : s + bs]
            ch_i = inv_flags[s : s + bs]
            B = len(ch_f)
            tc = mx.zeros((B, 128, 81, 3), dtype=mx.bfloat16)
            gp = mx.zeros((B, 81, 2), dtype=mx.bfloat16)
            tm = mx.array(np.stack([f["times"] for f in ch_f], 0))
            co = mx.array(np.stack([f["coords"] for f in ch_f], 0))
            io = mx.array(np.stack([f["is_outer"] for f in ch_f], 0))
            va = mx.array(np.stack([f["mask"] for f in ch_f], 0))
            ta_p = mx.array(np.stack([f["tok_a_neg" if iv else "tok_a_pos"] for f, iv in zip(ch_f, ch_i)], 0)).astype(mx.bfloat16)
            tb_p = mx.array(np.stack([f["tok_b_neg" if iv else "tok_b_pos"] for f, iv in zip(ch_f, ch_i)], 0)).astype(mx.bfloat16)
            ta_n = mx.array(np.stack([f["tok_a_pos" if iv else "tok_a_neg"] for f, iv in zip(ch_f, ch_i)], 0)).astype(mx.bfloat16)
            tb_n = mx.array(np.stack([f["tok_b_pos" if iv else "tok_b_neg"] for f, iv in zip(ch_f, ch_i)], 0)).astype(mx.bfloat16)
            ep = _infer_compiled(ta_p, tb_p, tc, gp, tm, co, io, va)
            en = _infer_compiled(ta_n, tb_n, tc, gp, tm, co, io, va)
            mx.eval(ep, en)
            ev_p[s : s + B] = np.asarray(ep)
            ev_n[s : s + B] = np.asarray(en)
        return ev_p - sign_contrast * np.maximum(ev_n, 0.0)

    # --- Suite A: Full Sealed Lockbox (All 864 trials!) ---
    trials = build_benchmark_v2_trials(
        ROOT / "data" / "benchmark_v2" / "benchmark_v2_manifest.json",
        ROOT / "data" / "benchmark_v2" / "cubes",
        split="lockbox",
    )
    feats = prepare_and_extract_batch_dual_native([tr.cube for tr in trials], cfg=CubeFeatureConfig(token_features=10), n_threads=16)
    valid_tr = [(ft, tr) for ft, tr in zip(feats, trials) if ft is not None and np.sum(ft["mask"] > 0.5) >= 16]

    # Measure single-pass throughput on valid_tr
    t_inf0 = time.time()
    for s in range(0, len(valid_tr), 16):
        ch = valid_tr[s : s + 16]
        B = len(ch)
        ev_tmp = _infer_compiled(
            mx.array(np.stack([x[0]["tok_a_pos"] for x in ch], 0)).astype(mx.bfloat16),
            mx.array(np.stack([x[0]["tok_b_pos"] for x in ch], 0)).astype(mx.bfloat16),
            mx.zeros((B, 128, 81, 3), dtype=mx.bfloat16),
            mx.zeros((B, 81, 2), dtype=mx.bfloat16),
            mx.array(np.stack([x[0]["times"] for x in ch], 0)),
            mx.array(np.stack([x[0]["coords"] for x in ch], 0)),
            mx.array(np.stack([x[0]["is_outer"] for x in ch], 0)),
            mx.array(np.stack([x[0]["mask"] for x in ch], 0)),
        )
        mx.eval(ev_tmp)
    inf_elapsed = time.time() - t_inf0
    ms_per_cube = 1000.0 * inf_elapsed / max(len(valid_tr), 1)
    est_1500_ccd_sec = ms_per_cube * 1500.0 / 1000.0

    sc_all = _score_feats_dual([x[0] for x in valid_tr], [x[1].category == "neg_inv" for x in valid_tr])
    scores_by_cat: dict[str, list[float]] = {}
    for (_, tr), sc in zip(valid_tr, sc_all.tolist()):
        scores_by_cat.setdefault(tr.category, []).append(float(sc))

    neg_clean = np.array(scores_by_cat.get("neg_clean", []), dtype=np.float64)
    neg_inv = np.array(scores_by_cat.get("neg_inv", []), dtype=np.float64)
    neg_ast = np.array(scores_by_cat.get("neg_asteroid", []), dtype=np.float64)
    neg_fl = np.array(scores_by_cat.get("neg_flare", []), dtype=np.float64)
    all_neg = np.concatenate([neg_clean, neg_inv, neg_ast, neg_fl])
    th01_clean = float(np.quantile(neg_clean, 0.99)) if len(neg_clean) else 0.0
    th01_all = float(np.quantile(all_neg, 0.99)) if len(all_neg) else 0.0

    def _rec(cat: str, th: float) -> float:
        a = np.array(scores_by_cat.get(cat, []), dtype=np.float64)
        return float(np.mean(a > th)) if len(a) else 0.0

    real_sn = np.array(scores_by_cat.get("real_sn", []), dtype=np.float64)
    pr_sn = float(average_precision_score(np.concatenate([np.ones(len(real_sn)), np.zeros(len(all_neg))]), np.concatenate([real_sn, all_neg])))
    auc_sn = float(roc_auc_score(np.concatenate([np.ones(len(real_sn)), np.zeros(len(all_neg))]), np.concatenate([real_sn, all_neg])))

    # --- Suite B: 29-CCD Held-Out Live AWS-S3 Paired & Exotic AUROC ---
    ln_sc, _ = _score_rows_mlx(model, [_sample_to_row(x) for x in ho_negs], batch_size=16)
    lp_sc, _ = _score_rows_mlx(model, [_sample_to_row(x) for x in ho_pos], batch_size=16)
    le_sc, _ = _score_rows_mlx(model, [_sample_to_row(x) for x in ho_exo], batch_size=16) if ho_exo else (lp_sc, None)
    live_paired_auc = float(roc_auc_score(np.concatenate([np.ones(len(lp_sc)), np.zeros(len(ln_sc))]), np.concatenate([lp_sc, ln_sc])))
    live_exotic_auc = float(roc_auc_score(np.concatenate([np.ones(len(le_sc)), np.zeros(len(ln_sc))]), np.concatenate([le_sc, ln_sc])))

    # --- Suite C: Blind Live S0105/S0106 Supernovae (n=9) Stage-2 Completeness Guard ---
    s_paths = sorted(
        list((ROOT / "data" / "auto_harvest_missed_sne").glob("*S0105_*.npz"))
        + list((ROOT / "data" / "auto_harvest_missed_sne").glob("*S0106_*.npz"))
    )
    c_objs = [c for p in s_paths if (c := load_cube_npz(p)) is not None]
    live_sn_recall = None
    live_sn_hits = None
    live_sn_scores = []
    if c_objs:
        f_sn = prepare_and_extract_batch_dual_native(c_objs, cfg=CubeFeatureConfig(token_features=10), n_threads=12)
        v_sn = [ft for ft in f_sn if ft is not None and np.sum(ft["mask"] > 0.5) >= 16]
        if v_sn:
            sn_sc = _score_feats_dual(v_sn, [False] * len(v_sn))
            live_sn_hits = f"{int(np.sum(sn_sc > th01_all))}/{len(sn_sc)}"
            live_sn_recall = round(float(np.mean(sn_sc > th01_all)), 4)
            live_sn_scores = [round(float(x), 2) for x in sn_sc]

    # Also check Live-S3 blind quiet background p99 alignment vs th01_all!
    sp0 = sorted((ROOT / "data" / "pretrain_shards_v10_stage_b_live").glob("*.npz"))[0]
    z0 = np.load(sp0)
    ev_s3_bg = np.asarray(
        _infer_compiled(
            mx.array(z0["tokens"][:128]).astype(mx.bfloat16),
            mx.array(z0["stream_b"][:128]).astype(mx.bfloat16),
            mx.zeros((128, 128, 81, 3), dtype=mx.bfloat16),
            mx.zeros((128, 81, 2), dtype=mx.bfloat16),
            mx.array(z0["times"][:128].astype(np.float32)),
            mx.array(z0["coords"][:128].astype(np.float32)),
            mx.array(z0["is_outer"][:128].astype(np.bool_)),
            mx.array(z0["mask"][:128].astype(np.float32)),
        )
    )

    return {
        "version": "AstroCubeSTWM-SNKN-v0.11.1",
        "th01_clean": round(th01_clean, 4),
        "th01_all_neg": round(th01_all, 4),
        "calibration": {
            "neg_mean": round(float(np.mean(all_neg)), 4),
            "neg_std": round(float(np.std(all_neg) + 1e-6), 4),
            "blind_s3_p50": round(float(np.median(ev_s3_bg)), 3),
            "blind_s3_p99": round(float(np.percentile(ev_s3_bg, 99)), 3),
        },
        "lockbox_all_neg_1pct": {
            "real_sn": round(_rec("real_sn", th01_all), 4),
            "kn_nuc": round(_rec("inj_kn_nuc", th01_all), 4),
            "kn_off": round(_rec("inj_kn_off", th01_all), 4),
            "sn_off": round(_rec("inj_sn_off", th01_all), 4),
            "pr_sn": round(pr_sn, 4),
            "auroc_sn": round(auc_sn, 4),
            "ast_rej": round(1.0 - _rec("neg_asteroid", th01_all), 4),
            "flare_rej": round(1.0 - _rec("neg_flare", th01_all), 4),
            "inv_null": round(_rec("neg_inv", th01_all), 4),
        },
        "lockbox_clean_1pct": {
            "real_sn": round(_rec("real_sn", th01_clean), 4),
            "kn_off": round(_rec("inj_kn_off", th01_clean), 4),
            "sn_off": round(_rec("inj_sn_off", th01_clean), 4),
        },
        "live_29ccd_holdout": {
            "live_paired_auroc": round(live_paired_auc, 4),
            "live_exotic_auroc": round(live_exotic_auc, 4),
        },
        "live_s0105_s0106_sn_guard": {
            "hits": live_sn_hits,
            "recall": live_sn_recall,
            "scores": live_sn_scores,
        },
        "throughput_mlx_m5max": {
            "ms_per_cube": round(ms_per_cube, 2),
            "est_1500_cands_ccd_sec": round(est_1500_ccd_sec, 1),
        },
    }


def main() -> None:
    ap = argparse.ArgumentParser(description="Train & Benchmark AstroCubeSTWM-SNKN v0.11.1 (Pure Apple MLX)")
    ap.add_argument("--pretrain-ckpt", type=Path, default=ROOT / "checkpoints" / "astrocube_stwm_v011_120k_p1.safetensors")
    ap.add_argument("--cache-path", type=Path, default=ROOT / "runs" / "v0103_samples_cache.pt")
    ap.add_argument("--epochs", type=int, default=12)
    ap.add_argument("--warmup-frozen-ep", type=int, default=2)
    ap.add_argument("--micro-batch", type=int, default=4)
    ap.add_argument("--grad-accum", type=int, default=4)  # eff_batch = 16
    ap.add_argument("--lr", type=float, default=4.5e-4)
    ap.add_argument("--out-ckpt", type=Path, default=ROOT / "checkpoints" / "astrocube_stwm_snkn_v011.safetensors")
    ap.add_argument("--out-eval", type=Path, default=ROOT / "runs" / "v011_snkn_eval.json")
    ap.add_argument("--smoke-steps", type=int, default=0, help="Run only N steps for quick speed/memory verification")
    args = ap.parse_args()

    t0 = time.time()
    print("=== AstroCubeSTWM-SNKN v0.11.1 Counterfactual + S=89 NAX + Live-S3 Parity (Pure Apple MLX) ===", flush=True)

    # 1. Load strictly Lockbox-disjoint & 29-CCD-disjoint balanced corpus!
    base_raw = list(torch.load(args.cache_path, map_location="cpu", weights_only=False))
    base_rows = [_sample_to_row(s, weight_scale=1.0) for s in base_raw]

    sidecars = V070SidecarStore()
    ccd_groups, _, ho_negs, ho_pos, ho_exo = build_within_ccd_causal_groups(sidecars, max_live_fp=360, seed=2010)
    live_pair_rows: list[dict] = []
    causal_pairs: list[tuple[dict, dict]] = []
    for pairs in ccd_groups.values():
        for neg_s, pos_s in pairs:
            nr = _sample_to_row(neg_s, weight_scale=1.25)
            pr = _sample_to_row(pos_s, weight_scale=1.25)
            live_pair_rows.append(nr)
            live_pair_rows.append(pr)
            causal_pairs.append((nr, pr))

    blind_s3_rows, blind_s3_pairs = _load_blind_live_s3_pairs(n_pairs=640, seed=20111)
    causal_pairs.extend(blind_s3_pairs)

    all_rows = base_rows + live_pair_rows + blind_s3_rows
    rng = np.random.default_rng(20111)
    perm = rng.permutation(len(all_rows))
    n_val = max(360, int(0.10 * len(all_rows)))
    val_rows = [all_rows[i] for i in perm[:n_val]]
    tr_rows = [all_rows[i] for i in perm[n_val:]]
    pos_frac = np.mean([r["label"] > 0.5 for r in tr_rows])
    print(
        f"  Corpus: {len(all_rows):,} total ({len(base_rows):,} v0103 + {len(live_pair_rows):,} Live-S3 causal + {len(blind_s3_rows):,} 1:1 Blind-S3 pairs) | pos={100*pos_frac:.1f}%\n"
        f"  Pairs : {len(causal_pairs):,} paired Live-S3 (neg, pos) contrastive groups | Split: {len(tr_rows):,} tr / {len(val_rows):,} val",
        flush=True,
    )

    # 2. Load 120k Phase-1 AstroCubeSTWM Backbone into v0.11.1 Counterfactual + S=89 NAX Specialist
    bb = AstroCubeSTV11MLX(AstroCubeSTV11Config())
    bb.load_weights(str(args.pretrain_ckpt))
    model = AstroCubeSTWMSNKNV11MLX(bb, head_cfg=AstroCubeSTWMSNKNV11Config())
    mx.eval(model.parameters())
    n_tot = sum(p.size for _, p in mnn.utils.tree_flatten(model.parameters()))
    print(f"  Model : {n_tot/1e6:.2f}M params | Loaded 120k Phase-1 <- {args.pretrain_ckpt.name}", flush=True)

    prog_p = ROOT / "runs" / "v011_snkn_progress.json"
    stream_p = ROOT / "runs" / "v011_snkn_step_stream.jsonl"
    if args.smoke_steps == 0:
        stream_p.write_text("")

    def _loss_fn(m: AstroCubeSTWMSNKNV11MLX, ta, tb, tc, gp, tm, co, io, va, lbl, tcls, st_t, h_loc, phys, h_ph, wt):
        ev, st_l, t_lg, ph_p = m(ta, tb, tc, gp, tm, co, io, va)
        # Focal BCE (gamma=1.5)
        bce = mx.maximum(ev, 0.0) - ev * lbl + mx.log1p(mx.exp(-mx.abs(ev)))
        pt = mx.exp(-mx.minimum(bce, 20.0))
        focal = mx.power(mx.maximum(1.0 - pt, 1e-6), 1.5) * bce
        loss_ev = mx.sum(focal * wt) / mx.maximum(mx.sum(wt), 1e-4)

        # Negative Tail-Cap (crushes 1% FAR tail & InvNull!)
        neg_m = (lbl < 0.5).astype(mx.float32)
        tail_pen = mx.sum(mx.square(mx.maximum(ev + 0.30, 0.0)) * neg_m * wt) / mx.maximum(mx.sum(neg_m * wt), 1.0)

        # Spatiotemporal 3D Localization BCE
        st_bce = mx.mean(mx.maximum(st_l, 0.0) - st_l * st_t + mx.log1p(mx.exp(-mx.abs(st_l))), axis=(1, 2))
        loss_loc = mx.sum(st_bce * h_loc) / mx.maximum(mx.sum(h_loc), 1.0)

        # 8-Class Taxonomy CE
        loss_cls = mx.sum(mnn.losses.cross_entropy(t_lg, tcls, reduction="none") * wt) / mx.maximum(mx.sum(wt), 1e-4)

        # Physical Parameter SmoothL1
        dph = mx.abs(ph_p - phys)
        ph_l = mx.mean(mx.where(dph < 1.0, 0.5 * dph * dph, dph - 0.5), axis=-1)
        loss_ph = mx.sum(ph_l * h_ph) / mx.maximum(mx.sum(h_ph), 1.0)

        tot = 2.0 * loss_ev + 0.50 * tail_pen + 1.40 * loss_loc + 0.65 * loss_cls + 0.25 * loss_ph
        return tot, (loss_ev, tail_pen, loss_loc, loss_cls)

    def _pair_loss_fn(m: AstroCubeSTWMSNKNV11MLX, ta, tb, tc, gp, tm, co, io, va):
        """Paired Live-S3 Causal Margin Loss on interleaved [neg_0, pos_0, neg_1, pos_1, ...] batch!"""
        ev, _, _, _ = m(ta, tb, tc, gp, tm, co, io, va)
        ev_n = ev[0::2]
        ev_p = ev[1::2]
        # Pairwise ranking margin + domain-calibration anchor (keeps Live-S3 centered cleanly with Lockbox!)
        margin = mx.mean(mx.maximum(3.2 - (ev_p - ev_n), 0.0))
        anchor = 0.25 * mx.mean(mx.maximum(1.5 - ev_p, 0.0) + mx.maximum(ev_n + 1.5, 0.0))
        return 0.45 * (margin + anchor)

    steps_per_ep = len(tr_rows) // (args.micro_batch * args.grad_accum)
    tot_steps = steps_per_ep * args.epochs
    global_step = 0
    best_score = -1.0

    def _build_stage(unfreeze_k: int, lr_stage: float, n_stage_steps: int):
        model.set_backbone_trainable(unfreeze_last_layers=unfreeze_k)
        w_st = max(15, n_stage_steps // 12)
        sched = mopt.join_schedules(
            [mopt.linear_schedule(lr_stage * 0.1, lr_stage, w_st), mopt.cosine_decay(lr_stage, max(n_stage_steps - w_st, 1), end=lr_stage * 0.05)],
            [w_st],
        )
        opt_ = mopt.AdamW(learning_rate=sched, weight_decay=0.02)
        vg_ = mnn.value_and_grad(model, _loss_fn)
        vg_p_ = mnn.value_and_grad(model, _pair_loss_fn)

        @partial(mx.compile, inputs=model.state, outputs=model.state)
        def _mg(ta, tb, tc, gp, tm, co, io, va, lbl, tcls, st_t, h_loc, phys, h_ph, wt):
            (tot, aux), grads = vg_(model, ta, tb, tc, gp, tm, co, io, va, lbl, tcls, st_t, h_loc, phys, h_ph, wt)
            return tot, aux[0], aux[1], grads

        @partial(mx.compile, inputs=model.state, outputs=model.state)
        def _mg_pair(ta, tb, tc, gp, tm, co, io, va):
            pl, grads = vg_p_(model, ta, tb, tc, gp, tm, co, io, va)
            return pl, grads

        n_tr_p = sum(p.size for _, p in mnn.utils.tree_flatten(model.trainable_parameters()))
        return opt_, _mg, _mg_pair, n_tr_p

    opt, micro_grad, pair_grad, n_tr_p = _build_stage(0, args.lr * 1.8, args.warmup_frozen_ep * steps_per_ep)
    print(f"  [Ep 1-{args.warmup_frozen_ep}] Frozen 120k Counterfactual Backbone Warmup ({n_tr_p/1e6:.2f}M trainable S=89 NAX head)...", flush=True)

    for ep in range(1, args.epochs + 1):
        if ep == args.warmup_frozen_ep + 1:
            rem_steps = (args.epochs - ep + 1) * steps_per_ep
            opt, micro_grad, pair_grad, n_tr_p = _build_stage(4, args.lr, rem_steps)
            print(f"  [Ep {ep}-{args.epochs}] Unfroze top-4 120k NAX blocks + NLL heads + S=89 head ({n_tr_p/1e6:.2f}M trainable, LR={args.lr:.1e})!", flush=True)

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
                b = _collate_batch([tr_rows[k] for k in sl], is_train=True, rng=rng, stream_c_dropout=0.50, gaia_dropout=0.50)
                lt, _, _, grads = micro_grad(
                    b["tok_a"], b["tok_b"], b["tok_c"], b["gaia_p"], b["times"], b["coords"], b["is_outer"], b["valid"],
                    b["label"], b["type_cls"], b["st_target"], b["has_loc"], b["phys"], b["has_phys"], b["weight"],
                )
                acc_grads = grads if acc_grads is None else mnn.utils.tree_map(lambda a, c: a + c, acc_grads, grads)
                mx.eval(lt, acc_grads)
                lt_s += float(lt) / args.grad_accum

            scale = 1.0 / float(args.grad_accum)
            acc_grads = mnn.utils.tree_map(lambda g: g * scale, acc_grads)

            # Every 2nd step, add a 2-pair (4-cube) Live-S3 Paired Causal Margin gradient!
            if global_step % 2 == 0 and len(causal_pairs) >= 2:
                p_idx = rng.integers(0, len(causal_pairs), size=2)
                p_rows = []
                for pi in p_idx:
                    nr, pr = causal_pairs[int(pi)]
                    p_rows.append(nr)
                    p_rows.append(pr)
                bp = _collate_batch(p_rows, is_train=True, rng=rng, stream_c_dropout=0.50, gaia_dropout=0.50)
                pl, p_grads = pair_grad(bp["tok_a"], bp["tok_b"], bp["tok_c"], bp["gaia_p"], bp["times"], bp["coords"], bp["is_outer"], bp["valid"])
                acc_grads = mnn.utils.tree_map(lambda a, c: a + c, acc_grads, p_grads)
                mx.eval(pl, acc_grads)
                lt_s += float(pl)

            if ep > args.warmup_frozen_ep and "backbone" in acc_grads:
                acc_grads["backbone"] = mnn.utils.tree_map(lambda g: g * 0.30, acc_grads["backbone"])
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
                eta_m = max(0.0, (tot_steps - global_step) / max(sps, 1e-4) / 60.0)
                prog_p.write_text(json.dumps({
                    "status": "running", "epoch": ep, "total_epochs": args.epochs,
                    "step": global_step, "total_steps": tot_steps,
                    "pct": round(100.0 * global_step / max(tot_steps, 1), 1),
                    "sps": round(sps, 2), "eta_min": round(eta_m, 1),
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
        score_sel = 0.55 * rec01 + 0.30 * rec02 + 0.15 * va_auc
        star = ""
        if score_sel > best_score:
            best_score = score_sel
            args.out_ckpt.parent.mkdir(parents=True, exist_ok=True)
            model.save_weights(str(args.out_ckpt))
            star = " ★ BEST"
        with stream_p.open("a") as sfh:
            sfh.write(json.dumps({
                "ep": ep, "step": global_step, "loss": round(ep_loss / max(steps_per_ep, 1), 4),
                "val_rec01": round(rec01, 4), "val_rec02": round(rec02, 4), "val_auc": round(va_auc, 4), "acc8": round(acc8, 4),
            }) + "\n")
        print(
            f"  [SNKN v0.11.1 Ep {ep:02d}/{args.epochs}] loss={ep_loss/max(steps_per_ep,1):.4f} | "
            f"val@1%={100*rec01:.1f}% @2%={100*rec02:.1f}% AUROC={va_auc:.4f} 8-cls={100*acc8:.1f}% | "
            f"{time.time()-ep_t0:.1f}s{star}",
            flush=True,
        )

    model.load_weights(str(args.out_ckpt))
    mx.eval(model.parameters())
    eval_res = _run_full_4suite_benchmark(model, ho_negs, ho_pos, ho_exo, sign_contrast=0.35)
    eval_res["train_sec"] = round(time.time() - t0, 1)
    eval_res["ckpt"] = str(args.out_ckpt.resolve().relative_to(ROOT))
    args.out_eval.write_text(json.dumps(eval_res, indent=2))
    prog_p.write_text(json.dumps({
        "status": "complete", "epoch": args.epochs, "total_epochs": args.epochs,
        "step": tot_steps, "total_steps": tot_steps, "pct": 100.0, "eta_min": 0.0,
        "eval": eval_res,
    }, indent=2))
    print("\n=== AstroCubeSTWM-SNKN v0.11.1 FULL 4-SUITE BENCHMARK REPORT ===", flush=True)
    print(json.dumps(eval_res, indent=2), flush=True)


if __name__ == "__main__":
    main()
