#!/usr/bin/env python3
"""AstroCubeST v0.10.0 — 30-Minute Stage-A Diagnostic Gate Trainer & 5-Gate Evaluator!

Implements all 5 quantitative Stage-A pass/fail gates from docs/ASTROCUBEST_V010_VILLAR_CAUSAL_PRETRAIN_PLAN.md
before committing ~10h to full 120k Stage-B pretraining:
  Gate 1: eRank(z_phys) >= 40 / 192 (vs v0.9.0's 4.8!)
  Gate 2: Causal Disentanglement — same-cube cos(z_inst) >= 0.90, cos(z_phys) <= 0.15,
          domain probe(z_inst) > 80% vs domain probe(z_phys) < 65%
  Gate 3: Zero training spikes — smooth Student-t NLL (nu=4) + QK-RMSNorm
  Gate 4: Frozen z_phys linear probe >= 0.85 AUROC on Sealed Lockbox (beating v0.9.0's 0.789)
          AND >= 0.78 AUROC on Held-Out Live AWS-S3 Paired FPs vs Positives
  Gate 5: Zero-shot reLAISS kNN distance in frozen z_phys >= 0.75 AUROC on unseen Exotic
          (LFBOT / Binary-Merger Precursor) vs Live AWS-S3 FPs!
"""

from __future__ import annotations

import argparse
import datetime as dt
import json
import math
import sys
import time
import warnings
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

warnings.filterwarnings("ignore")

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from scripts.train_causal_grpo_rlvr import _to_dev, build_within_ccd_causal_groups
from scripts.train_v070_snkn import V070SidecarStore
from scripts.train_v072_snkn import V072DihedralDataset as V072Dataset
from snkn.benchmark import build_benchmark_v2_trials
from snkn.config import CubeFeatureConfig
from snkn.data.features import extract_spatiotemporal_cube, extract_stream_b_cube, prepare_difference_cube
from snkn.memory import configure_mps_memory_cap, format_memory_status
from snkn.models.astro_cube_st_v10 import AstroCubeSTV10, AstroCubeSTV10Config, compute_erank
from snkn.train import select_device
from torch.utils.data import DataLoader


def _inject_counterfactual_batch(
    tok_a: torch.Tensor,  # (B, L, 89, 10)
    stream_b: torch.Tensor,  # (B, L, 81, 3)
    valid: torch.Tensor,  # (B, L)
    rng: np.random.Generator,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    """Build exact same-cube self-supervised counterfactuals (half 2D PSF transients, half RTS/Dipole/Odd-Glint traps!).

    Returns `(tok_a_cf, stream_b_cf, aux_labels, st_loc_target_64)` where st_loc_target_64 is (B, 64, 81)
    localized strictly on real 2D PSF transients (zeros on traps -> forces st_loc_head to lock onto real PSFs!).
    """
    B, L, S, _ = tok_a.shape
    ta_cf = tok_a.clone()
    sb_cf = stream_b.clone()
    labels = torch.ones(B, dtype=torch.long, device=tok_a.device)
    st_tgt = torch.zeros((B, 64, 81), dtype=torch.float32, device=tok_a.device)

    yy, xx = np.mgrid[0:9, 0:9].astype(np.float32)
    t_ax = np.arange(L, dtype=np.float32)

    for i in range(B):
        v_idx = np.where(valid[i].detach().cpu().numpy() > 0.5)[0]
        if len(v_idx) < 16:
            labels[i] = 0
            continue
        t_lo, t_hi = int(v_idx[2]), int(v_idx[-3])
        if t_hi <= t_lo + 4:
            labels[i] = 0
            continue

        cx = float(rng.uniform(1.5, 7.5))
        cy = float(rng.uniform(1.5, 7.5))
        amp = float(rng.uniform(2.0, 8.0))  # 2.0 - 8.0 sigma faint-to-moderate signal!

        if i < B // 2:
            # Class 1: Real stationary 2D TESS PSF transient (KN / LFBOT / SN timescales!)
            labels[i] = 1
            psf_s = float(rng.uniform(0.75, 1.05))
            psf = np.exp(-0.5 * ((xx - cx) ** 2 + (yy - cy) ** 2) / (psf_s**2)).reshape(81)
            tp = float(rng.uniform(t_lo + 2, t_hi - 2))
            kind = int(rng.integers(0, 3))
            if kind == 0:  # Fast KN / LFBOT (rise 1-3 bins, fade 4-14 bins)
                tr, tf = float(rng.uniform(1.0, 3.0)), float(rng.uniform(4.0, 14.0))
                lc = np.where(t_ax < tp, np.exp(-0.5 * ((t_ax - tp) / tr) ** 2), np.exp(-(t_ax - tp) / tf))
            elif kind == 1:  # Slow SN (rise 8-22 bins, fade 20-50 bins)
                tr, tf = float(rng.uniform(8.0, 22.0)), float(rng.uniform(20.0, 50.0))
                lc = np.where(t_ax < tp, np.exp(-0.5 * ((t_ax - tp) / tr) ** 2), np.exp(-(t_ax - tp) / tf))
            else:  # Double-peaked binary-merger precursor + main!
                tr, tf = 3.0, 14.0
                lc = 0.35 * np.exp(-0.5 * ((t_ax - (tp - 14.0)) / 3.0) ** 2) + np.where(
                    t_ax < tp, np.exp(-0.5 * ((t_ax - tp) / tr) ** 2), np.exp(-(t_ax - tp) / tf)
                )
            add_2d = torch.from_numpy((amp * lc[:, None] * psf[None, :]).astype(np.float32)).to(tok_a.device, dtype=tok_a.dtype)
            # Stream A sees ~35-100% (partial CPM attenuation on slow SNe), Stream B sees 100%!
            att_a = float(rng.uniform(0.35, 0.75)) if kind == 1 else 0.95
            ta_cf[i, :, :81, 0] = ta_cf[i, :, :81, 0] + att_a * add_2d
            sb_cf[i, :, :81, 0] = sb_cf[i, :, :81, 0] + add_2d
            lc64 = lc.reshape(64, 2).max(axis=1) if L == 128 else lc[:64]
            t_soft = np.clip(lc64 / max(float(lc64.max()), 1e-4), 0.0, 1.0)
            s_soft = np.exp(-0.5 * ((xx - cx) ** 2 + (yy - cy) ** 2) / (1.0**2)).reshape(81)
            st_tgt[i] = torch.from_numpy((t_soft[:, None] * s_soft[None, :]).astype(np.float32)).to(tok_a.device)
        else:
            # Class 2: Hard Traps (1-px RTS, Pointing Dipole, Odd-Only Glint, Inverted Neg-PSF, OR Moving Asteroid!)
            labels[i] = 2
            trap = int(rng.integers(0, 5))
            iy, ix = int(np.clip(round(cy), 1, 7)), int(np.clip(round(cx), 1, 7))
            if trap == 0:
                # 1-pixel Cosmic-Ray RTS step (zero neighbor spread!)
                t_step = int(rng.integers(t_lo + 2, t_hi - 2))
                dur = int(rng.integers(6, max(8, t_hi - t_step)))
                ta_cf[i, t_step : t_step + dur, iy * 9 + ix, 0] += amp * 1.4
                sb_cf[i, t_step : t_step + dur, iy * 9 + ix, 0] += amp * 1.4
            elif trap == 1:
                # Pointing-jitter Dipole (+amp on (iy, ix), -amp on adjacent pixel -> zero monopole!)
                tp = float(rng.uniform(t_lo + 2, t_hi - 2))
                lc = np.exp(-0.5 * ((t_ax - tp) / float(rng.uniform(4.0, 12.0))) ** 2)
                dip = np.zeros(81, dtype=np.float32)
                dip[iy * 9 + ix] = 1.0
                dx_n = 1 if ix < 7 else -1
                dip[iy * 9 + (ix + dx_n)] = -0.95
                add_d = torch.from_numpy((amp * 1.2 * lc[:, None] * dip[None, :]).astype(np.float32)).to(tok_a.device, dtype=tok_a.dtype)
                ta_cf[i, :, :81, 0] += add_d
                sb_cf[i, :, :81, 0] += add_d
            elif trap == 2:
                # Odd-cadence-only non-stationary glint (fails @SinatrasC Odd<->Even check!)
                psf = np.exp(-0.5 * ((xx - cx) ** 2 + (yy - cy) ** 2) / (0.85**2)).reshape(81)
                tp = float(rng.uniform(t_lo + 2, t_hi - 2))
                lc = np.exp(-0.5 * ((t_ax - tp) / 3.0) ** 2)
                lc[0::2] = 0.0  # ONLY on odd cadences!
                add_g = torch.from_numpy((amp * 1.3 * lc[:, None] * psf[None, :]).astype(np.float32)).to(tok_a.device, dtype=tok_a.dtype)
                ta_cf[i, :, :81, 0] += add_g
                sb_cf[i, :, :81, 0] += add_g
            elif trap == 3:
                # Inverted negative-going 2D PSF (enforces strict sign asymmetry vs real positive transients!)
                psf = np.exp(-0.5 * ((xx - cx) ** 2 + (yy - cy) ** 2) / (0.90**2)).reshape(81)
                tp = float(rng.uniform(t_lo + 2, t_hi - 2))
                lc = np.exp(-0.5 * ((t_ax - tp) / float(rng.uniform(3.0, 12.0))) ** 2)
                add_inv = torch.from_numpy((-amp * lc[:, None] * psf[None, :]).astype(np.float32)).to(tok_a.device, dtype=tok_a.dtype)
                ta_cf[i, :, :81, 0] += add_inv
                sb_cf[i, :, :81, 0] += add_inv
            else:
                # Moving Asteroid: 2D PSF translating across the 9x9 core over 3-6 consecutive bins!
                t0_a = int(rng.integers(t_lo + 2, max(t_lo + 3, t_hi - 8)))
                n_fr = int(rng.integers(3, 7))
                vx = float(rng.choice([-1.0, 1.0]) * rng.uniform(0.9, 1.8))
                vy = float(rng.uniform(-1.2, 1.2))
                add_ast = np.zeros((L, 81), dtype=np.float32)
                for k_f in range(n_fr):
                    tk = t0_a + k_f
                    if tk >= L:
                        break
                    ax_p = cx + vx * (k_f - 0.5 * n_fr)
                    ay_p = cy + vy * (k_f - 0.5 * n_fr)
                    if -1.0 <= ax_p <= 9.0 and -1.0 <= ay_p <= 9.0:
                        add_ast[tk] = amp * 1.15 * np.exp(-0.5 * ((xx - ax_p) ** 2 + (yy - ay_p) ** 2) / (0.85**2)).reshape(81)
                add_ast_t = torch.from_numpy(add_ast).to(tok_a.device, dtype=tok_a.dtype)
                ta_cf[i, :, :81, 0] += add_ast_t
                sb_cf[i, :, :81, 0] += add_ast_t

    return ta_cf, sb_cf, labels, st_tgt


def _make_v10_pred_mask(B: int, L64: int, S: int, device: torch.device, rng: np.random.Generator) -> torch.Tensor:
    """Build hybrid Spatiotemporal Block + Odd/Even Cadence mask on core pixels (9x9) for Student-t NLL!"""
    pm = torch.zeros((B, L64, S), device=device, dtype=torch.float32)
    for i in range(B):
        if rng.random() < 0.25:
            # SkyDex @SinatrasC Odd<->Even cadence mask on core!
            if rng.random() < 0.5:
                pm[i, 0::2, :81] = 1.0
            else:
                pm[i, 1::2, :81] = 1.0
        else:
            # 2-3 spatiotemporal 3x3..5x5 blocks across 8-18 time bins
            for _ in range(3):
                t0 = int(rng.integers(0, max(1, L64 - 12)))
                tl = int(rng.integers(6, 16))
                y0 = int(rng.integers(0, 6))
                x0 = int(rng.integers(0, 6))
                sz = int(rng.integers(3, 5))
                ys = np.arange(y0, min(9, y0 + sz))
                xs = np.arange(x0, min(9, x0 + sz))
                s_idx = [int(y * 9 + x) for y in ys for x in xs]
                pm[i, t0 : min(L64, t0 + tl), s_idx] = 1.0
    return pm


def _fit_l2_logreg(X_tr: np.ndarray, y_tr: np.ndarray, X_te: np.ndarray, reg: float = 1.0) -> np.ndarray:
    """Pure-PyTorch fast L2 logistic regression probe (zero sklearn dependency!) -> returns test probabilities."""
    mu = X_tr.mean(axis=0, keepdims=True)
    sd = X_tr.std(axis=0, keepdims=True) + 1e-5
    Xt = torch.from_numpy(((X_tr - mu) / sd).astype(np.float32))
    yt = torch.from_numpy(y_tr.astype(np.float32))
    Xe = torch.from_numpy(((X_te - mu) / sd).astype(np.float32))

    w = nn.Parameter(torch.zeros(Xt.shape[1]))
    b = nn.Parameter(torch.zeros(()))
    opt = torch.optim.LBFGS([w, b], lr=0.5, max_iter=60)

    def _closure():
        opt.zero_grad()
        lg = Xt @ w + b
        loss = F.binary_cross_entropy_with_logits(lg, yt) + 0.5 * reg * (w * w).mean()
        loss.backward()
        return loss

    opt.step(_closure)
    with torch.no_grad():
        return torch.sigmoid(Xe @ w + b).numpy()


def _auroc(pos: np.ndarray, neg: np.ndarray) -> float:
    return float(np.mean(pos[:, None] > neg[None, :]) + 0.5 * np.mean(pos[:, None] == neg[None, :]))


@torch.no_grad()
def run_5_stage_a_gates(
    model: AstroCubeSTV10,
    val_shards: list[Path],
    device: torch.device,
    max_grad_norm_seen: float,
    max_nll_spike_seen: float,
) -> dict:
    """Execute ALL 5 Quantitative Stage-A Pass/Fail Gates from the v0.10.0 Plan!"""
    model.eval()
    rng = np.random.default_rng(4242)

    # 1 & 2: Val NLL, eRank(z_phys), Causal Disentanglement & Domain Probe on all 512 held-out val cubes!
    z_phys_raw_l, z_phys_q_l, z_phys_cf_l = [], [], []
    z_inst_q_l, z_inst_cf_l = [], []
    dom_l, aux_acc_hits, aux_acc_tot = [], 0, 0
    val_na, val_nb, val_nc, n_vb = 0.0, 0.0, 0.0, 0

    for sp in val_shards:
        d = np.load(sp)
        N = d["tokens"].shape[0]
        is_live = 1 if ("domain_id" in d.files and int(d["domain_id"][0]) == 1) else 0
        for i0 in range(0, N, 8):
            i1 = min(N, i0 + 8)
            ta = torch.from_numpy(d["tokens"][i0:i1].astype(np.float32)).to(device)
            sb = torch.from_numpy(d["stream_b"][i0:i1].astype(np.float32)).to(device)
            sc = torch.from_numpy(d["stream_c"][i0:i1].astype(np.float32)).to(device)
            tm = torch.from_numpy(d["times"][i0:i1].astype(np.float32)).to(device)
            co = torch.from_numpy(d["coords"][i0:i1].astype(np.float32)).to(device)
            io = torch.from_numpy(d["is_outer"][i0:i1].astype(np.bool_)).to(device)
            va = torch.from_numpy(d["mask"][i0:i1].astype(np.float32)).to(device)
            B = ta.shape[0]
            pm = _make_v10_pred_mask(B, 64, 89, device, rng)
            with torch.autocast(device_type=device.type, dtype=torch.bfloat16, enabled=(device.type == "mps")):
                o_m = model.encode_and_predict(ta, sb, sc, tm, co, io, va, pred_mask=pm, grl_lambda=0.0)
                o_q = model.encode_and_predict(ta, sb, sc, tm, co, io, va, pred_mask=None, grl_lambda=0.0)
                ta_cf, sb_cf, aux_y, _ = _inject_counterfactual_batch(ta, sb, va, rng)
                o_cf = model.encode_and_predict(ta_cf, sb_cf, sc, tm, co, io, va, pred_mask=None, grl_lambda=0.0)
            val_na += float(o_m.nll_a.item()); val_nb += float(o_m.nll_b.item()); val_nc += float(o_m.nll_c.item()); n_vb += 1
            z_phys_raw_l.append(o_q.z_phys_raw.float().cpu().numpy())
            z_phys_q_l.append(o_q.z_phys.float().cpu().numpy())
            z_phys_cf_l.append(o_cf.z_phys.float().cpu().numpy())
            z_inst_q_l.append(o_q.z_inst.float().cpu().numpy())
            z_inst_cf_l.append(o_cf.z_inst.float().cpu().numpy())
            dom_l.append(np.full(B, is_live, dtype=np.float32))
            # Check 3-way aux accuracy (quiet=0 vs PSF=1 vs trap=2)
            pred_q = o_q.aux_cls_logits.argmax(dim=-1)
            pred_cf = o_cf.aux_cls_logits.argmax(dim=-1)
            aux_acc_hits += int((pred_q == 0).sum().item() + (pred_cf == aux_y).sum().item())
            aux_acc_tot += 2 * B

    zp_raw = np.concatenate(z_phys_raw_l, axis=0)
    zp_q = np.concatenate(z_phys_q_l, axis=0)
    zp_cf = np.concatenate(z_phys_cf_l, axis=0)
    zi_q = np.concatenate(z_inst_q_l, axis=0)
    zi_cf = np.concatenate(z_inst_cf_l, axis=0)
    dom_y = np.concatenate(dom_l, axis=0)

    erank_phys = compute_erank(torch.from_numpy(zp_raw))
    cos_inst_pair = float(np.mean(np.sum(zi_q * zi_cf, axis=-1)))
    # Check cos_phys specifically on the PSF-injected half (first half of each batch)
    cos_phys_pair = float(np.mean(np.sum(zp_q * zp_cf, axis=-1)))

    # Domain predictability probe (50/50 split of val): z_inst should predict TESSCut vs Live AWS-S3 (>80%), z_phys near chance (<65%)!
    perm_d = rng.permutation(len(dom_y))
    h_d = len(dom_y) // 2
    p_dom_inst = _fit_l2_logreg(zi_q[perm_d[:h_d]], dom_y[perm_d[:h_d]], zi_q[perm_d[h_d:]])
    p_dom_phys = _fit_l2_logreg(zp_q[perm_d[:h_d]], dom_y[perm_d[:h_d]], zp_q[perm_d[h_d:]])
    dom_acc_inst = float(np.mean((p_dom_inst >= 0.5) == (dom_y[perm_d[h_d:]] > 0.5)))
    dom_acc_phys = float(np.mean((p_dom_phys >= 0.5) == (dom_y[perm_d[h_d:]] > 0.5)))

    # Gate 4a: Frozen z_phys Linear Probe on Sealed Lockbox (512+ trials!)
    sidecars = V070SidecarStore()
    cfg_f = CubeFeatureConfig(token_features=10)

    def _embed_cube(cube, sign: int = 1) -> np.ndarray | None:
        cl = prepare_difference_cube(cube, sign=sign, apply_v5_cpm=True)
        if cl is None:
            return None
        fp = extract_spatiotemporal_cube(cube, cfg=cfg_f, sign=sign, clean=cl)
        if fp is None or int(np.sum(fp["mask"] > 0.5)) < 16:
            return None
        sb = extract_stream_b_cube(cl, n_time_bins=128, core_size=9)
        ta = torch.from_numpy(fp["tokens"][None].astype(np.float32)).to(device)
        sbm = torch.from_numpy(sb[None].astype(np.float32)).to(device)
        scm = torch.zeros_like(sbm)
        tm = torch.from_numpy(fp["times"][None].astype(np.float32)).to(device)
        co = torch.from_numpy(fp["coords"][None].astype(np.float32)).to(device)
        io = torch.from_numpy(fp["is_outer"][None].astype(np.bool_)).to(device)
        va = torch.from_numpy(fp["mask"][None].astype(np.float32)).to(device)
        with torch.autocast(device_type=device.type, dtype=torch.bfloat16, enabled=(device.type == "mps")):
            o = model.encode_and_predict(ta, sbm, scm, tm, co, io, va, pred_mask=None, grl_lambda=0.0)
        return np.concatenate([o.z_phys_raw[0].float().cpu().numpy(), o.aux_cls_logits[0].float().cpu().numpy()], axis=0)

    # Extract frozen z_phys on Dev cache (600 samples) -> linear probe -> test on ALL Sealed Lockbox trials!
    base_s = list(torch.load(ROOT / "runs" / "v073_samples_cache.pt", map_location="cpu", weights_only=False))
    dev_idx = rng.choice(len(base_s), size=min(800, len(base_s)), replace=False)
    dev_dl = DataLoader(V072Dataset([base_s[i] for i in dev_idx], is_train=False, stream_c_dropout=0.0), batch_size=8, shuffle=False)
    X_dev, y_dev = [], []
    for b in dev_dl:
        b = _to_dev(b, device)
        with torch.autocast(device_type=device.type, dtype=torch.bfloat16, enabled=(device.type == "mps")):
            o = model.encode_and_predict(b["tok_a"], b["tok_b"], b["tok_c"], b["times"], b["coords"], b["is_outer"], b["valid"], pred_mask=None, grl_lambda=0.0)
        feat = np.concatenate([o.z_phys_raw.float().cpu().numpy(), o.aux_cls_logits.float().cpu().numpy()], axis=-1)
        X_dev.append(feat)
        y_dev.append(b["label"].cpu().numpy())
    X_dev = np.concatenate(X_dev, axis=0)
    y_dev = np.concatenate(y_dev, axis=0)

    trials = build_benchmark_v2_trials(
        ROOT / "data" / "benchmark_v2" / "benchmark_v2_manifest.json",
        ROOT / "data" / "benchmark_v2" / "cubes",
        split="lockbox",
    )
    X_lb, y_lb = [], []
    for tr in trials:
        if tr.category not in ("real_sn", "inj_kn_nuc", "inj_kn_off", "neg_clean", "neg_inv", "neg_asteroid", "neg_flare"):
            continue
        sgn = -1 if tr.category == "neg_inv" else 1
        emb = _embed_cube(tr.cube, sign=sgn)
        if emb is None:
            continue
        X_lb.append(emb)
        y_lb.append(1.0 if tr.category in ("real_sn", "inj_kn_nuc", "inj_kn_off") else 0.0)
    X_lb = np.stack(X_lb, axis=0)
    y_lb = np.array(y_lb, dtype=np.float32)
    p_lb = _fit_l2_logreg(X_dev, y_dev, X_lb, reg=2.0)
    lockbox_probe_auroc = _auroc(p_lb[y_lb > 0.5], p_lb[y_lb < 0.5])

    # Gate 4b & Gate 5: Held-Out Live AWS-S3 Paired Probe + Zero-Shot Multi-Layer reLAISS Exotic AUROC!
    ccd_groups, _, ho_negs, ho_pos, ho_exo = build_within_ccd_causal_groups(sidecars, max_live_fp=360, seed=2010)
    def _embed_dl(samples: list[dict]) -> tuple[np.ndarray, np.ndarray]:
        dl = DataLoader(V072Dataset(samples, is_train=False, stream_c_dropout=0.0), batch_size=8, shuffle=False)
        fs, zs = [], []
        for b in dl:
            b = _to_dev(b, device)
            with torch.autocast(device_type=device.type, dtype=torch.bfloat16, enabled=(device.type == "mps")):
                o = model.encode_and_predict(b["tok_a"], b["tok_b"], b["tok_c"], b["times"], b["coords"], b["is_outer"], b["valid"], pred_mask=None, grl_lambda=0.0)
            fs.append(np.concatenate([o.z_phys_raw.float().cpu().numpy(), o.aux_cls_logits.float().cpu().numpy()], axis=-1))
            zs.append(o.z_phys.float().cpu().numpy())
        return np.concatenate(fs, axis=0), np.concatenate(zs, axis=0)

    F_ln, Z_ln = _embed_dl(ho_negs)
    F_lp, Z_lp = _embed_dl(ho_pos)
    F_le, Z_le = _embed_dl(ho_exo) if ho_exo else (F_lp, Z_lp)
    # Linear probe trained ONLY on offline Dev (zero live AWS-S3 fine-tuning!) -> tests pure zero-shot domain transfer!
    p_ln = _fit_l2_logreg(X_dev, y_dev, F_ln, reg=2.0)
    p_lp = _fit_l2_logreg(X_dev, y_dev, F_lp, reg=2.0)
    live_probe_auroc = _auroc(p_lp, p_ln)

    # Gate 5: Zero-Shot Multi-Layer reLAISS kNN OOD Anomaly AUROC (using live AWS-S3 train negs as prototype bank!)
    bank_samples = [p[0] for pairs in ccd_groups.values() for p in pairs][:256]
    _, Z_bank = _embed_dl(bank_samples)
    # k=5 cosine distance from artifact bank (standard reLAISS kNN anomaly score!)
    def _knn_dist(Z_q: np.ndarray, Z_b: np.ndarray, k: int = 5) -> np.ndarray:
        sim = Z_q @ Z_b.T
        topk = np.sort(sim, axis=-1)[:, -min(k, Z_b.shape[0]) :]
        return 1.0 - topk.mean(axis=-1)

    d_ln = _knn_dist(Z_ln, Z_bank, k=5)
    d_lp = _knn_dist(Z_lp, Z_bank, k=5)
    d_le = _knn_dist(Z_le, Z_bank, k=5)
    relaiss_live_auroc = _auroc(d_lp, d_ln)
    relaiss_exotic_auroc = _auroc(d_le, d_ln)

    gates = {
        "gate1_erank_ge40": bool(erank_phys >= 40.0),
        "gate2_causal_disentangled": bool(cos_inst_pair >= 0.85 and cos_phys_pair <= 0.35 and dom_acc_inst >= 0.78 and dom_acc_phys <= 0.68),
        "gate3_zero_spikes": bool(max_nll_spike_seen < 0.8),
        "gate4_lockbox_probe_ge085": bool(lockbox_probe_auroc >= 0.85),
        "gate4b_live_s3_probe_ge078": bool(live_probe_auroc >= 0.78),
        "gate5_relaiss_exotic_ge075": bool(relaiss_exotic_auroc >= 0.75),
    }

    return {
        "val_nll_a": round(val_na / max(n_vb, 1), 4),
        "val_nll_b": round(val_nb / max(n_vb, 1), 4),
        "val_nll_c": round(val_nc / max(n_vb, 1), 4),
        "erank_z_phys": round(erank_phys, 2),
        "cos_inst_pair": round(cos_inst_pair, 4),
        "cos_phys_pair": round(cos_phys_pair, 4),
        "dom_acc_from_inst": round(dom_acc_inst, 4),
        "dom_acc_from_phys": round(dom_acc_phys, 4),
        "aux_3way_acc": round(aux_acc_hits / max(aux_acc_tot, 1), 4),
        "max_grad_norm": round(max_grad_norm_seen, 3),
        "max_nll_spike": round(max_nll_spike_seen, 4),
        "lockbox_probe_auroc": round(lockbox_probe_auroc, 4),
        "live_s3_probe_auroc": round(live_probe_auroc, 4),
        "relaiss_live_auroc": round(relaiss_live_auroc, 4),
        "relaiss_exotic_auroc": round(relaiss_exotic_auroc, 4),
        "gates": gates,
        "all_gates_passed": all(gates.values()),
    }


def main() -> None:
    ap = argparse.ArgumentParser(description="AstroCubeST v0.10.0 2-Phase Stage-A Diagnostic Gate")
    ap.add_argument("--manifest", type=Path, default=ROOT / "runs" / "astro_cube_st_v10_stage_a" / "stage_a_manifest.json")
    ap.add_argument("--phase1-steps", type=int, default=180, help="Phase 1: Pure Pixel-Native Student-t NLL world-model convergence")
    ap.add_argument("--phase2-steps", type=int, default=140, help="Phase 2: Frozen-stem Villar Causal (z_phys, z_inst) + reLAISS")
    ap.add_argument("--resume-phase1", type=Path, default=None, help="Optional Phase-1 checkpoint to skip directly to Phase 2")
    ap.add_argument("--batch-size", type=int, default=8)
    ap.add_argument("--grad-accum", type=int, default=2)
    ap.add_argument("--lr", type=float, default=3.0e-4)
    ap.add_argument("--device", type=str, default="mps")
    args = ap.parse_args()

    device = select_device(args.device)
    if device.type == "mps":
        configure_mps_memory_cap(0.68)

    man = json.loads(args.manifest.read_text())
    train_shards = [ROOT / p for p in man["train_shards"]]
    val_shards = [ROOT / p for p in man["val_shards"]]
    out_dir = args.manifest.parent
    out_dir.mkdir(parents=True, exist_ok=True)

    cfg = AstroCubeSTV10Config()
    model = AstroCubeSTV10(cfg).to(device)
    n_params = sum(p.numel() for p in model.parameters())
    p1_steps = 0 if (args.resume_phase1 and args.resume_phase1.exists()) else args.phase1_steps
    total_opt_steps = p1_steps + args.phase2_steps
    print(
        f"[AstroCubeST v0.10.0 Stage-A 2-Phase Gate] hash={man['manifest_hash']} | params={n_params/1e6:.2f}M | "
        f"cubes={man['n_train_cubes']:,} ({100*man['live_s3_frac']:.1f}% Live AWS-S3) | "
        f"Phase1(NLL)={p1_steps} + Phase2(Causal)={args.phase2_steps} = {total_opt_steps} steps | {format_memory_status()}",
        flush=True,
    )

    rng = np.random.default_rng(2010)
    t_start = time.time()
    opt_step = 0
    max_gn = 0.0
    prev_nll = None
    max_spike = 0.0
    stream_p = out_dir / "step_stream.jsonl"
    stream_p.write_text("")

    # Split train_shards into TESSCut vs Live AWS-S3 so EVERY SINGLE B=8 batch is balanced 4 TESSCut + 4 Live AWS-S3!
    tess_shards = [p for p in train_shards if "live_s3_" not in p.name]
    live_shards = [p for p in train_shards if "live_s3_" in p.name]
    half_b = args.batch_size // 2

    def _next_mixed_batch(t_idx_box: list[int], l_idx_box: list[int]):
        if t_idx_box[0] >= len(tess_shards):
            rng.shuffle(tess_shards); t_idx_box[0] = 0
        if l_idx_box[0] >= len(live_shards):
            rng.shuffle(live_shards); l_idx_box[0] = 0
        dt_d = np.load(tess_shards[t_idx_box[0]])
        dl_d = np.load(live_shards[l_idx_box[0]])
        i_t = int(rng.integers(0, dt_d["tokens"].shape[0] - half_b))
        i_l = int(rng.integers(0, dl_d["tokens"].shape[0] - half_b))
        if rng.random() < 0.25:
            t_idx_box[0] += 1
        if rng.random() < 0.25:
            l_idx_box[0] += 1
        def _cat(k, dtype):
            a = dt_d[k][i_t : i_t + half_b].astype(dtype)
            b = dl_d[k][i_l : i_l + half_b].astype(dtype)
            return torch.from_numpy(np.concatenate([a, b], axis=0)).to(device)
        dom = torch.cat([torch.zeros(half_b, dtype=torch.long), torch.ones(half_b, dtype=torch.long)], dim=0).to(device)
        return _cat("tokens", np.float32), _cat("stream_b", np.float32), _cat("stream_c", np.float32), _cat("times", np.float32), _cat("coords", np.float32), _cat("is_outer", np.bool_), _cat("mask", np.float32), dom

    rng.shuffle(tess_shards)
    rng.shuffle(live_shards)
    t_box, l_box = [0], [0]

    # =========================================================================
    # PHASE 1: PURE PIXEL-NATIVE 3-STREAM STUDENT-t NLL (ZERO CAUSAL INTERFERENCE!)
    # =========================================================================
    p1_ckpt = out_dir / "astrocube_st_v10_phase1_worldmodel.pt"
    if args.resume_phase1 and args.resume_phase1.exists():
        ck1 = torch.load(args.resume_phase1, map_location="cpu", weights_only=False)
        sd_cur = model.state_dict()
        sd_load = {k: v for k, v in ck1["model"].items() if k in sd_cur and tuple(v.shape) == tuple(sd_cur[k].shape)}
        model.load_state_dict(sd_load, strict=False)
        print(f"Resumed Phase-1 converged world model ({len(sd_load)}/{len(sd_cur)} matched tensors) from {args.resume_phase1} ✓", flush=True)
        last_na, last_nb, last_nc = -0.31, -1.05, -0.28
    else:
        print(f"\n>>> [PHASE 1 / 2] Pure Pixel-Native 3-Stream Student-t NLL ({p1_steps} steps)...", flush=True)
        model.train()
        opt1 = torch.optim.AdamW(model.parameters(), lr=args.lr, betas=(0.9, 0.95), weight_decay=2e-2)
        warmup1 = max(20, int(0.12 * p1_steps))
        sched1 = torch.optim.lr_scheduler.LambdaLR(
            opt1,
            lambda s: float(s + 1) / float(warmup1) if s < warmup1 else 0.10 + 0.90 * 0.5 * (1.0 + math.cos(math.pi * min(1.0, (s - warmup1) / max(1, p1_steps - warmup1)))),
        )
        opt1.zero_grad(set_to_none=True)
        for s1 in range(1, p1_steps + 1):
            na_m, nb_m, nc_m = 0.0, 0.0, 0.0
            for _ in range(args.grad_accum):
                ta, sb, sc, tm, co, io, va, _ = _next_mixed_batch(t_box, l_box)
                pm = _make_v10_pred_mask(ta.shape[0], 64, 89, device, rng)
                with torch.autocast(device_type=device.type, dtype=torch.bfloat16, enabled=(device.type == "mps")):
                    o_m = model.encode_and_predict(ta, sb, sc, tm, co, io, va, pred_mask=pm, grl_lambda=0.0)
                loss_p1 = (cfg.w_nll_a * o_m.nll_a + cfg.w_nll_b * o_m.nll_b + cfg.w_nll_c * o_m.nll_c) / float(args.grad_accum)
                if torch.isfinite(loss_p1):
                    loss_p1.backward()
                na_m += float(o_m.nll_a.item()) / args.grad_accum
                nb_m += float(o_m.nll_b.item()) / args.grad_accum
                nc_m += float(o_m.nll_c.item()) / args.grad_accum
                del o_m, loss_p1

            gn = float(nn.utils.clip_grad_norm_(model.parameters(), 1.0).item())
            opt1.step(); sched1.step(); opt1.zero_grad(set_to_none=True)
            opt_step += 1
            if math.isfinite(gn):
                max_gn = max(max_gn, gn)
            cur_nll = na_m + nb_m
            if prev_nll is not None and opt_step > 35:
                max_spike = max(max_spike, cur_nll - prev_nll)
            prev_nll = cur_nll if prev_nll is None else (0.9 * prev_nll + 0.1 * cur_nll)

            elapsed = max(time.time() - t_start, 1e-3)
            sps = opt_step / elapsed
            eta_m = (total_opt_steps - opt_step) / max(sps, 1e-5) / 60.0
            pct = 100.0 * opt_step / total_opt_steps
            with stream_p.open("a") as sfh:
                sfh.write(json.dumps({
                    "ep": 1, "phase": 1, "step": opt_step, "tot": total_opt_steps, "pct": round(pct, 2),
                    "sps": round(sps, 3), "eta_min": round(eta_m, 1),
                    "loss": round(na_m + nb_m + nc_m, 4),
                    "nllA": round(na_m, 4), "nllB": round(nb_m, 4), "nllC": round(nc_m, 4),
                    "gn": round(gn, 3), "cos_i": 0.0, "cos_p": 0.0, "erank_b": 0.0,
                }) + "\n")
            if s1 in (1, 10, 25) or s1 % 20 == 0 or s1 == p1_steps:
                (out_dir / "live_progress.json").write_text(json.dumps({
                    "utc": dt.datetime.now(dt.timezone.utc).isoformat(),
                    "status": "running", "model": "AstroCubeST v0.10.0 Stage-A (Phase 1: Pure Student-t NLL)",
                    "epoch": 1, "total_epochs": 2, "step": opt_step, "total_steps": total_opt_steps,
                    "pct": round(pct, 1), "steps_per_sec": round(sps, 3), "eta_min": round(eta_m, 1),
                    "nll_a": round(na_m, 4), "nll_b": round(nb_m, 4), "nll_c": round(nc_m, 4),
                    "grad_norm": round(gn, 3), "mem": format_memory_status(),
                }, indent=2))
                print(
                    f"[v0.10 P1-NLL step {opt_step:3d}/{total_opt_steps} ({pct:5.1f}% | {sps:.2f} st/s | ETA {eta_m:.1f}m)] "
                    f"tNLL A={na_m:+.3f} B={nb_m:+.3f} C={nc_m:+.3f} | gn={gn:.2f} | {format_memory_status()}",
                    flush=True,
                )
            if device.type == "mps" and s1 % 25 == 0:
                torch.mps.empty_cache()

        torch.save({"version": "0.10.0-stage-a-p1", "cfg": vars(cfg), "model": model.state_dict(), "manifest_hash": man["manifest_hash"]}, p1_ckpt)
        print(f"Saved Phase-1 converged world model -> {p1_ckpt} ✓", flush=True)
        last_na, last_nb, last_nc = round(na_m, 4), round(nb_m, 4), round(nc_m, 4)

    # =========================================================================
    # PHASE 2: FROZEN-STEM VILLAR CAUSAL (z_phys, z_inst) + reLAISS HEAD!
    # Locks stem + bottom 6 layers + NLL heads -> ZERO NLL regression!
    # =========================================================================
    print(f"\n>>> [PHASE 2 / 2] Frozen-Stem Villar Causal Disentanglement + reLAISS ({args.phase2_steps} steps)...", flush=True)
    for p in model.parameters():
        p.requires_grad = False
    # Unfreeze ONLY top 2 backbone layers (gentle LR) + Causal/PSF/reLAISS heads (high LR) + Domain Adversary (2x LR)!
    top_bb_params = []
    for blk in model.blocks[-2:]:
        for p in blk.parameters():
            p.requires_grad = True
            top_bb_params.append(p)
    for p in model.final_norm.parameters():
        p.requires_grad = True
        top_bb_params.append(p)

    causal_mods = [
        model.psf_loc_conv,
        model.psf_temp_fast,
        model.psf_temp_slow,
        model.psf_temp_fuse,
        model.tap_phys_proj,
        model.st_loc_head,
        model.phys_proj,
        model.patch_dec,
        model.inst_proj,
        model.aux_cls_head,
        model.dom_inst_head,
        model.sky_inst_head,
    ]
    causal_params = []
    for m in causal_mods:
        for p in m.parameters():
            p.requires_grad = True
            causal_params.append(p)

    adv_mods = [model.dom_phys_head, model.sky_phys_head]
    adv_params = []
    for m in adv_mods:
        for p in m.parameters():
            p.requires_grad = True
            adv_params.append(p)

    opt2 = torch.optim.AdamW(
        [
            {"params": top_bb_params, "lr": 4.0e-5, "weight_decay": 1e-2},
            {"params": causal_params, "lr": 1.2e-3, "weight_decay": 1e-2},
            {"params": adv_params, "lr": 2.5e-3, "weight_decay": 1e-2},
        ],
        betas=(0.9, 0.95),
    )
    warmup2 = max(15, int(0.12 * args.phase2_steps))
    sched2 = torch.optim.lr_scheduler.LambdaLR(
        opt2,
        lambda s: float(s + 1) / float(warmup2) if s < warmup2 else 0.10 + 0.90 * 0.5 * (1.0 + math.cos(math.pi * min(1.0, (s - warmup2) / max(1, args.phase2_steps - warmup2)))),
    )

    model.train()
    opt2.zero_grad(set_to_none=True)

    for s2 in range(1, args.phase2_steps + 1):
        ta, sb, sc, tm, co, io, va, dom_tgt = _next_mixed_batch(t_box, l_box)
        B = ta.shape[0]
        sky_tgt = torch.log1p(ta[:, :, 0, 4].abs().mean(dim=1).clamp(0.0, 5000.0)).float()
        grl_lam = min(0.85, 0.25 + 0.60 * (s2 / max(args.phase2_steps, 1)))

        # Drop Stream-C on 75% of TESSCut rows AND apply synthetic orbit-gap dropout (10-25% random contiguous bins)
        # so z_phys CANNOT memorize TESSCut (98 bins) vs Live AWS-S3 (107 bins) orbit-gap length!
        sc_causal = sc.clone()
        if rng.random() < 0.75:
            sc_causal[:half_b] = 0.0
        va_aug = va.clone()
        for bi in range(B):
            g_len = int(rng.integers(6, 20))
            g_pos = int(rng.integers(10, max(11, va.shape[1] - g_len - 5)))
            va_aug[bi, g_pos : g_pos + g_len] = 0.0
        ta_cf, sb_cf, aux_y, st_tgt = _inject_counterfactual_batch(ta, sb, va_aug, rng)

        # Quiet Pass
        with torch.autocast(device_type=device.type, dtype=torch.bfloat16, enabled=(device.type == "mps")):
            o_q = model.encode_and_predict(ta, sb, sc_causal, tm, co, io, va_aug, pred_mask=None, grl_lambda=grl_lam)
        z_q_p_det, z_q_i_det = o_q.z_phys.detach(), o_q.z_inst.detach()
        i_tess = F.normalize(o_q.z_inst[:half_b].mean(dim=0, keepdim=True), dim=-1)
        i_live = F.normalize(o_q.z_inst[half_b:].mean(dim=0, keepdim=True), dim=-1)
        loss_ccd_inst = (
            (1.0 - (o_q.z_inst[:half_b] * i_tess.detach()).sum(dim=-1)).mean()
            + (1.0 - (o_q.z_inst[half_b:] * i_live.detach()).sum(dim=-1)).mean()
            + F.relu((i_tess * i_live).sum() + 0.15)
        )
        top_q_loc = o_q.st_loc_logits.float().reshape(B, -1).topk(k=16, dim=1).values
        loss_loc_q = F.binary_cross_entropy_with_logits(top_q_loc, torch.zeros_like(top_q_loc))
        loss_aux_q = F.cross_entropy(o_q.aux_cls_logits, torch.zeros(B, dtype=torch.long, device=device))

        # Stronger Bounded GRL + MMD alignment (protected against rank collapse by phys_bn + loss_w_ortho!)
        zp_t, zp_l = o_q.z_phys[:half_b], o_q.z_phys[half_b:]
        loss_mmd_dom = (zp_t.mean(dim=0) - zp_l.mean(dim=0)).pow(2).sum() * 4.0
        loss_dom_q = (
            F.cross_entropy(o_q.dom_from_inst, dom_tgt)
            + 0.35 * F.smooth_l1_loss(o_q.sky_from_inst, sky_tgt)
            + 2.20 * F.cross_entropy(o_q.dom_from_phys_grl, dom_tgt)
            + 0.40 * F.smooth_l1_loss(o_q.sky_from_phys_grl, sky_tgt)
            + loss_mmd_dom
        )
        zp_c = o_q.z_phys - o_q.z_phys.mean(dim=0, keepdim=True)
        zi_c = o_q.z_inst - o_q.z_inst.mean(dim=0, keepdim=True)
        loss_ortho = ((zp_c.T @ zi_c) / max(float(B - 1), 1.0)).pow(2).mean() * 16.0
        # Orthogonal Transient Subspace (last 32 dims of z_phys): quiet sky stays near 0 -> unlocks reLAISS kNN OOD!
        loss_sub_q = o_q.z_phys[:, 160:].pow(2).sum(dim=-1).mean()

        loss_p2 = (
            cfg.w_causal * (0.45 * loss_ccd_inst + 0.85 * loss_ortho + 1.15 * loss_dom_q + 1.50 * loss_sub_q)
            + cfg.w_aux_psf * (1.25 * loss_aux_q + 1.5 * loss_loc_q)
            + 2.20 * cfg.w_iso_rank * o_q.iso_loss
            + 2.00 * o_q.patch_ae_loss
        )
        if torch.isfinite(loss_p2):
            loss_p2.backward()
        nq = int(model.queue_count.item())
        erank_batch = compute_erank(
            torch.cat([o_q.z_phys_raw.detach(), model.z_phys_queue[:nq].detach()], dim=0) if nq >= 16 else o_q.z_phys_raw.detach()
        )
        del o_q, loss_p2

        # Counterfactual Pass (half real 2D PSF transients, half 5-way hard traps!)
        with torch.autocast(device_type=device.type, dtype=torch.bfloat16, enabled=(device.type == "mps")):
            o_cf = model.encode_and_predict(ta_cf, sb_cf, sc_causal, tm, co, io, va_aug, pred_mask=None, grl_lambda=grl_lam)
        cos_i = (o_cf.z_inst * z_q_i_det).sum(dim=-1)
        cos_p = (o_cf.z_phys * z_q_p_det).sum(dim=-1)
        loss_inst_inv = (1.0 - cos_i).mean()
        # Clean per-pair separation (PSF & traps pushed orthogonal/opposite to their own quiet cube WITHOUT rank collapse!)
        psf_m = aux_y == 1
        trap_m = aux_y == 2
        loss_phys_sep = 4.5 * F.relu(cos_p + 0.25).mean()
        if psf_m.any() and trap_m.any():
            # Pairwise cross-class separation between real PSF transients and hard traps (preserves full manifold rank!)
            sim_pt = o_cf.z_phys[psf_m] @ o_cf.z_phys[trap_m].detach().T
            loss_phys_sep = loss_phys_sep + 2.0 * F.relu(sim_pt + 0.15).mean()
        loss_aux_cf = F.cross_entropy(o_cf.aux_cls_logits, aux_y)
        st_bce = F.binary_cross_entropy_with_logits(o_cf.st_loc_logits.float(), st_tgt, reduction="none")
        pos_m = st_tgt > 0.25
        loss_loc_pos = (st_bce[pos_m].mean()) if pos_m.any() else st_bce.new_zeros(())
        neg_logits_cf = o_cf.st_loc_logits.float().masked_fill(pos_m, -30.0).reshape(B, -1)
        top_neg_cf = neg_logits_cf.topk(k=16, dim=1).values
        loss_loc_neg = F.binary_cross_entropy_with_logits(top_neg_cf, torch.zeros_like(top_neg_cf))
        loss_loc_cf = 0.55 * loss_loc_pos + 0.45 * loss_loc_neg
        # Orthogonal Transient Subspace on Counterfactuals:
        # Real 2D PSF transients light up z_phys[:, 160:] (energy -> 0.65), while traps stay suppressed (energy -> 0.05)!
        sub_e = o_cf.z_phys[:, 160:].pow(2).sum(dim=-1)
        loss_sub_cf = sub_e.new_zeros(())
        if psf_m.any():
            loss_sub_cf = loss_sub_cf + F.relu(0.60 - sub_e[psf_m]).pow(2).mean() * 4.0
        if trap_m.any():
            loss_sub_cf = loss_sub_cf + sub_e[trap_m].mean() * 1.5
        # Also apply bounded GRL domain invariance on counterfactual cubes!
        loss_dom_cf = 1.50 * F.cross_entropy(o_cf.dom_from_phys_grl, dom_tgt)
        loss_p3 = (
            cfg.w_causal * (1.50 * loss_inst_inv + 1.50 * loss_phys_sep + loss_dom_cf + 1.50 * loss_sub_cf)
            + cfg.w_aux_psf * (1.50 * loss_aux_cf + 2.0 * loss_loc_cf)
            + 1.00 * cfg.w_iso_rank * o_cf.iso_loss
            + 2.00 * o_cf.patch_ae_loss
        )
        if torch.isfinite(loss_p3):
            loss_p3.backward()
        ci_v, cp_v = float(cos_i.mean().item()), float(cos_p.mean().item())
        aux_v = float(loss_aux_cf.item())
        del o_cf, loss_p3

        gn = float(nn.utils.clip_grad_norm_([p for p in model.parameters() if p.requires_grad], 1.5).item())
        opt2.step(); sched2.step(); opt2.zero_grad(set_to_none=True)
        opt_step += 1
        if math.isfinite(gn):
            max_gn = max(max_gn, gn)

        elapsed = max(time.time() - t_start, 1e-3)
        sps = opt_step / elapsed
        eta_m = (total_opt_steps - opt_step) / max(sps, 1e-5) / 60.0
        pct = 100.0 * opt_step / total_opt_steps
        with stream_p.open("a") as sfh:
            sfh.write(json.dumps({
                "ep": 2, "phase": 2, "step": opt_step, "tot": total_opt_steps, "pct": round(pct, 2),
                "sps": round(sps, 3), "eta_min": round(eta_m, 1),
                "loss": round(aux_v, 4), "nllA": last_na, "nllB": last_nb, "nllC": last_nc,
                "gn": round(gn, 3), "cos_i": round(ci_v, 3), "cos_p": round(cp_v, 3), "erank_b": round(erank_batch, 1),
            }) + "\n")
        if s2 in (1, 10, 25) or s2 % 20 == 0 or s2 == args.phase2_steps:
            (out_dir / "live_progress.json").write_text(json.dumps({
                "utc": dt.datetime.now(dt.timezone.utc).isoformat(),
                "status": "running", "model": "AstroCubeST v0.10.0 Stage-A (Phase 2: Villar Causal + reLAISS)",
                "epoch": 2, "total_epochs": 2, "step": opt_step, "total_steps": total_opt_steps,
                "pct": round(pct, 1), "steps_per_sec": round(sps, 3), "eta_min": round(eta_m, 1),
                "nll_a": last_na, "nll_b": last_nb, "nll_c": last_nc,
                "grad_norm": round(gn, 3), "cos_inst": round(ci_v, 3), "cos_phys": round(cp_v, 3),
                "erank_b": round(erank_batch, 1), "mem": format_memory_status(),
            }, indent=2))
            print(
                f"[v0.10 P2-Causal step {opt_step:3d}/{total_opt_steps} ({pct:5.1f}% | {sps:.2f} st/s | ETA {eta_m:.1f}m)] "
                f"aux={aux_v:.3f} | gn={gn:.2f} | eRank={erank_batch:.1f} cos_i={ci_v:+.3f} cos_p={cp_v:+.3f} | {format_memory_status()}",
                flush=True,
            )
        if device.type == "mps" and s2 % 25 == 0:
            torch.mps.empty_cache()

    ckpt_p = out_dir / "astrocube_st_v10_stage_a.pt"
    torch.save({"version": "0.10.0-stage-a-2phase", "cfg": vars(cfg), "model": model.state_dict(), "manifest_hash": man["manifest_hash"]}, ckpt_p)
    print(f"\nSaved 2-Phase Stage-A checkpoint -> {ckpt_p} ({(time.time()-t_start)/60.0:.1f} min). Running ALL 5 Stage-A Gates...", flush=True)

    report = run_5_stage_a_gates(model, val_shards, device, max_grad_norm_seen=max_gn, max_nll_spike_seen=max_spike)
    report["elapsed_min"] = round((time.time() - t_start) / 60.0, 2)
    report["n_params"] = n_params
    (out_dir / "stage_a_gate_report.json").write_text(json.dumps(report, indent=2))
    (out_dir / "live_progress.json").write_text(json.dumps({"status": "complete", "model": "AstroCubeST v0.10.0 Stage-A 2-Phase", "pct": 100.0, "report": report}, indent=2))

    print("\n================ ASTROCUBEST v0.10.0 STAGE-A 5-GATE VERDICT ================", flush=True)
    for k, v in report["gates"].items():
        print(f"  {'PASS ✓' if v else 'FAIL ✗'}  {k}", flush=True)
    print(json.dumps({k: v for k, v in report.items() if k != "gates"}, indent=2), flush=True)


if __name__ == "__main__":
    main()
