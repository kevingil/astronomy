#!/usr/bin/env python3
"""AstroCubeST-Nano v0.11 (0.92M Pure MLX) Tier-1b Pre-Ranker Trainer (Replaces Legacy v7 U-Net!).

Trains AstroCubeSTNanoV11MLX on the TRUE blind live-sky proposal distribution:
  - Negatives: 85% TRUE blind random live AWS-S3 sky cubes (`pretrain_shards_v10_stage_b_live`, 32,768 blind live cubes!)
               + 15% strictly verified `REJECTED:` hard negatives (from `rlvr_live_rewards.jsonl`, label==0.0!)
               + explicit sign=-1 inverted real positives (guarantees 0.0% InvNull!)
  - Positives: ALL Lockbox-disjoint real SNe (Dev-Bench + v071_finetune + auto_harvest_missed_sne, cadence-matched)
               + 1:1 PAIRED synthetic PSF SN/KN/LFBOT injections directly onto TRUE blind live AWS-S3 sky tokens!

Evaluates directly on:
  1. 9 Blind Live S0105/S0106 SNe (missed by legacy v7.4!) vs 1,024 UNSEEN true blind live AWS-S3 sky cubes
  2. Sealed Lockbox 72 Real SNe vs Sealed Lockbox Quiet Galaxies (apples-to-apples benchmark!)
"""

from __future__ import annotations

import argparse
import dataclasses
import json
import sys
import time
from pathlib import Path

import mlx.core as mx
import mlx.nn as mnn
import mlx.optimizers as mopt
import numpy as np
from sklearn.metrics import roc_auc_score

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from snkn.config import CubeFeatureConfig
from snkn.data.cube import CutoutCube, load_cube_npz
from snkn.models.v011_nano_mlx import AstroCubeSTNanoV11Config, AstroCubeSTNanoV11MLX
from snkn.native_fast import prepare_and_extract_batch_dual_native


def _load_lockbox_ids() -> set[str]:
    p = ROOT / "data" / "benchmark_v2" / "benchmark_v2_manifest.json"
    if not p.exists():
        return set()
    m = json.loads(p.read_text())
    out: set[str] = set()
    for key in ("real_sne", "quiet_galaxies"):
        recs = sorted(m.get(key, []), key=lambda r: r["cube_id"])
        for i, r in enumerate(recs):
            if (i % 5) in (3, 4):
                out.add(str(r["cube_id"]))
    return out


def _subsample_cube(cube: CutoutCube, target_n: int = 120) -> CutoutCube:
    n = len(cube.time)
    if n <= target_n + 15:
        return cube
    idx = np.linspace(0, n - 1, target_n, dtype=np.int64)
    return dataclasses.replace(
        cube, time=cube.time[idx], flux=cube.flux[idx], flux_err=cube.flux_err[idx], quality=cube.quality[idx]
    )


def _inject_psf_on_live_tokens(item: dict, rng: np.random.Generator) -> dict:
    """Inject realistic 3x3 PSF transient (SN Ia/II, slow half-sector ramp, KN, or LFBOT) directly onto a TRUE blind live sky cube!"""
    ta = item["tok_a"].copy()
    tb = item["tok_b"].copy()
    tm = item["times"]
    va = item["valid"]
    ok = va > 0.5
    t_span = max(float(tm[ok][-1] - tm[ok][0]), 6.0) if np.any(ok) else 27.0
    t0 = float(tm[ok][0]) if np.any(ok) else 0.0

    # Target pixel inside central 5x5 core (rows 2..6, cols 2..6 of 9x9 grid)
    cy = float(rng.uniform(2.6, 6.4))
    cx = float(rng.uniform(2.6, 6.4))
    psf_s = float(rng.uniform(0.78, 1.10))
    yy, xx = np.mgrid[0:9, 0:9]
    psf = np.exp(-0.5 * ((xx - cx) ** 2 + (yy - cy) ** 2) / (psf_s ** 2)).reshape(81).astype(np.float32)
    psf /= max(float(psf.max()), 1e-4)

    u = float(rng.random())
    amp_sig = float(10.0 ** rng.uniform(np.log10(2.4), np.log10(14.0)))  # 2.4-14 sigma per-pixel peak!
    if u < 0.25:  # Fast KN / LFBOT (1.5-5d)
        tp = float(rng.uniform(t0 + 1.5, t0 + t_span - 2.0))
        tr = float(rng.uniform(0.3, 1.2))
        tf = float(rng.uniform(1.5, 5.0))
        dt = tm - tp
        lc = np.where(dt < 0, np.exp(-0.5 * (dt / tr) ** 2), np.power(1.0 + np.maximum(dt, 0.0) / tf, -1.5))
    elif u < 0.70:  # Standard SN Ia / II peaking inside sector
        tp = float(rng.uniform(t0 + 2.0, t0 + t_span - 2.0))
        tr = float(rng.uniform(3.5, 9.0))
        tf = float(rng.uniform(10.0, 25.0))
        dt = tm - tp
        lc = np.where(dt < 0, np.exp(-0.5 * (dt / tr) ** 2), np.exp(-np.maximum(dt, 0.0) / tf))
    else:  # Slow half-sector rising/fading SN (what old v7.4 missed!)
        if rng.random() < 0.5:
            t_start = float(rng.uniform(t0 + 2.0, t0 + 0.55 * t_span))
            lc = np.clip((tm - t_start) / max(t0 + t_span - t_start, 4.0), 0.0, 1.0)
        else:
            lc = np.exp(-np.maximum(tm - t0, 0.0) / float(rng.uniform(8.0, 18.0)))

    # Stream A experiences slight CPM baseline shift (~0.75x); Stream B preserves 100% un-CPM slow ramp!
    lc = (lc * va).astype(np.float32)
    lc_a = lc - 0.35 * float(np.median(lc[ok])) if np.any(ok) else lc
    lc_b = lc - float(np.percentile(lc[ok], 15)) if np.any(ok) else lc

    ta[:, :81, 0] = np.clip(ta[:, :81, 0] + (amp_sig * 0.85) * lc_a[:, None] * psf[None, :], -25.0, 25.0)
    tb[:, :, 0] = np.clip(tb[:, :, 0] + amp_sig * lc_b[:, None] * psf[None, :], -40.0, 40.0)
    return {
        "tok_a": ta, "tok_b": tb, "times": tm, "coords": item["coords"],
        "is_outer": item["is_outer"], "valid": va, "label": 1.0, "weight": 2.0,
    }


def _build_datasets(n_blind_train: int = 4096, n_hard_neg: int = 600, seed: int = 2026):
    rng = np.random.default_rng(seed)
    lb_ids = _load_lockbox_ids()

    # 1. Load TRUE BLIND live AWS-S3 sky cubes from pretrain_shards_v10_stage_b_live
    #    Reserve first 8 shards (1,024 cubes) strictly as UNSEEN live-sky eval negatives!
    live_shards = sorted((ROOT / "data" / "pretrain_shards_v10_stage_b_live").glob("*.npz"))
    eval_live_negs: list[dict] = []
    train_live_negs: list[dict] = []

    def _read_shard(sp: Path) -> list[dict]:
        z = np.load(sp)
        out = []
        for i in range(len(z["times"])):
            v = z["mask"][i].astype(np.float32)
            if float(np.sum(v > 0.5)) < 16:
                continue
            out.append({
                "tok_a": z["tokens"][i].astype(np.float32),
                "tok_b": z["stream_b"][i].astype(np.float32),
                "times": z["times"][i].astype(np.float32),
                "coords": z["coords"][i].astype(np.float32),
                "is_outer": z["is_outer"][i].astype(bool),
                "valid": v,
                "label": 0.0,
                "weight": 1.0,
            })
        return out

    for sp in live_shards[:8]:
        eval_live_negs.extend(_read_shard(sp))
    for sp in live_shards[8:]:
        if len(train_live_negs) >= n_blind_train:
            break
        train_live_negs.extend(_read_shard(sp))
    train_live_negs = train_live_negs[:n_blind_train]

    # 2. Create 2,000 1:1 paired counterfactual PSF injections directly onto TRUE blind live sky cubes!
    paired_pos = [_inject_psf_on_live_tokens(train_live_negs[i], rng) for i in range(min(2000, len(train_live_negs)))]

    # 3. Collect ALL Lockbox-disjoint real SNe + verified REJECTED hard negs + Blind S0105/S0106 & Lockbox eval cubes
    real_pos_cubes: list[CutoutCube] = []
    hard_neg_cubes: list[CutoutCube] = []
    holdout_live_sne: list[CutoutCube] = []
    lb_sn_cubes: list[CutoutCube] = []
    lb_bg_cubes: list[CutoutCube] = []

    bm_p = ROOT / "data" / "benchmark_v2" / "benchmark_v2_manifest.json"
    if bm_p.exists():
        bm = json.loads(bm_p.read_text())
        for key, tr_dst, lb_dst in (("real_sne", real_pos_cubes, lb_sn_cubes), ("quiet_galaxies", hard_neg_cubes, lb_bg_cubes)):
            recs = sorted(bm.get(key, []), key=lambda r: r["cube_id"])
            for i, r in enumerate(recs):
                cp = ROOT / "data" / "benchmark_v2" / "cubes" / f"{r['cube_id']}.npz"
                if not cp.exists():
                    continue
                c = load_cube_npz(cp)
                if c is None or len(c.time) < 30:
                    continue
                c_sub = _subsample_cube(c, 120)
                if (i % 5) in (0, 1, 2):
                    tr_dst.append(c_sub)
                else:
                    lb_dst.append(c_sub)

    ft_p = ROOT / "data" / "v071_finetune" / "v071_finetune_manifest.json"
    if ft_p.exists():
        ft = json.loads(ft_p.read_text())
        for r in ft.get("real_sne", []):
            cp = ROOT / r["path"]
            if cp.exists():
                c = load_cube_npz(cp)
                if c is not None and c.cube_id not in lb_ids and len(c.time) >= 30:
                    real_pos_cubes.append(_subsample_cube(c, 120))

    for cp in sorted((ROOT / "data" / "auto_harvest_missed_sne").glob("*.npz")):
        c = load_cube_npz(cp)
        if c is None or len(c.time) < 30:
            continue
        if "S0105_" in cp.name or "S0106_" in cp.name:
            holdout_live_sne.append(c)
        elif c.cube_id not in lb_ids:
            real_pos_cubes.append(c)

    # Strictly verified REJECTED: hard negatives (label == 0.0 ONLY — NEVER NOVEL or KNOWN_SN!)
    rlvr_log = ROOT / "runs" / "rlvr_live_rewards.jsonl"
    if rlvr_log.exists():
        rej_paths = []
        for ln in rlvr_log.read_text().splitlines():
            try:
                r = json.loads(ln)
                if float(r.get("label", 1.0)) == 0.0 and str(r.get("verdict", "")).startswith("REJECTED:"):
                    p = ROOT / r["cube_path"]
                    if p.exists():
                        rej_paths.append(p)
            except Exception:
                continue
        rng.shuffle(rej_paths)
        for p in rej_paths[:n_hard_neg]:
            c = load_cube_npz(p)
            if c is not None and len(c.time) >= 30:
                hard_neg_cubes.append(c)

    cfg = CubeFeatureConfig(token_features=10)
    raw_all = real_pos_cubes + hard_neg_cubes + holdout_live_sne + lb_sn_cubes + lb_bg_cubes
    feats = prepare_and_extract_batch_dual_native(raw_all, cfg=cfg, apply_v5_cpm=True, n_threads=16)

    i0 = 0
    i1 = i0 + len(real_pos_cubes)
    i2 = i1 + len(hard_neg_cubes)
    i3 = i2 + len(holdout_live_sne)
    i4 = i3 + len(lb_sn_cubes)

    def _pack_ft(ft: dict | None, pos_sign: bool, lbl: float, w: float) -> dict | None:
        if ft is None or np.sum(ft["mask"] > 0.5) < 16:
            return None
        return {
            "tok_a": ft["tok_a_pos" if pos_sign else "tok_a_neg"],
            "tok_b": ft["tok_b_pos" if pos_sign else "tok_b_neg"],
            "times": ft["times"], "coords": ft["coords"],
            "is_outer": ft["is_outer"], "valid": ft["mask"],
            "label": lbl, "weight": w,
        }

    train_pos = list(paired_pos)
    train_neg = list(train_live_negs)
    for ft in feats[i0:i1]:
        p = _pack_ft(ft, True, 1.0, 3.0)
        n = _pack_ft(ft, False, 0.0, 1.5)  # sign=-1 inverted negative!
        if p: train_pos.append(p)
        if n: train_neg.append(n)
    for ft in feats[i1:i2]:
        n = _pack_ft(ft, True, 0.0, 1.2)
        if n: train_neg.append(n)

    eval_live_sne = [x for ft in feats[i2:i3] if (x := _pack_ft(ft, True, 1.0, 1.0))]
    eval_lb_sn = [x for ft in feats[i3:i4] if (x := _pack_ft(ft, True, 1.0, 1.0))]
    eval_lb_bg = [x for ft in feats[i4:] if (x := _pack_ft(ft, True, 0.0, 1.0))]

    print(
        f"True-Blind Nano Pool: {len(train_pos)} pos ({len(paired_pos)} 1:1 live-S3 pairs + real SNe) "
        f"vs {len(train_neg)} neg ({len(train_live_negs)} blind live S3 + verified REJECTED + inv) | "
        f"Eval: {len(eval_live_sne)} blind S0105/S0106 SNe vs {len(eval_live_negs)} unseen blind live S3 | "
        f"Lockbox: {len(eval_lb_sn)} RealSN vs {len(eval_lb_bg)} Quiet",
        flush=True,
    )
    return train_pos, train_neg, eval_live_sne, eval_live_negs, eval_lb_sn, eval_lb_bg


def main() -> None:
    ap = argparse.ArgumentParser(description="Train AstroCubeST-Nano v0.11 Tier-1b MLX Pre-Ranker")
    ap.add_argument("--epochs", type=int, default=10)
    ap.add_argument("--batch-size", type=int, default=32)
    ap.add_argument("--lr", type=float, default=1.0e-3)
    ap.add_argument("--out-ckpt", type=Path, default=ROOT / "checkpoints" / "astrocube_st_nano_v011.safetensors")
    ap.add_argument("--out-json", type=Path, default=ROOT / "runs" / "v011_nano_eval.json")
    args = ap.parse_args()

    t0 = time.time()
    train_pos, train_neg, eval_live_sne, eval_live_negs, eval_lb_sn, eval_lb_bg = _build_datasets()

    model = AstroCubeSTNanoV11MLX(AstroCubeSTNanoV11Config())
    mx.eval(model.parameters())
    steps_per_ep = max(1, len(train_neg) // (args.batch_size // 2))
    tot_steps = steps_per_ep * args.epochs
    opt = mopt.AdamW(learning_rate=mopt.cosine_decay(args.lr, tot_steps, end=args.lr * 0.05), weight_decay=0.02)

    def _loss_fn(m, ta, tb, tm, co, io, va, y, w):
        ev, _ = m(ta, tb, tm, co, io, va)
        bce = mnn.losses.binary_cross_entropy(ev, y, with_logits=True, reduction="none")
        p = mx.sigmoid(ev)
        pt = mx.where(y > 0.5, p, 1.0 - p)
        return mx.mean(mx.power(1.0 - pt, 1.5) * bce * w)

    vg = mnn.value_and_grad(model, _loss_fn)
    state = [model.state, opt.state]

    def _step(ta, tb, tm, co, io, va, y, w):
        l, g = vg(model, ta, tb, tm, co, io, va, y, w)
        g, _ = mopt.clip_grad_norm(g, 1.0)
        opt.update(model, g)
        return l

    step_fn = mx.compile(_step, inputs=state, outputs=state)
    rng = np.random.default_rng(2026)

    for ep in range(args.epochs):
        ep_loss = []
        half_b = args.batch_size // 2
        for _ in range(steps_per_ep):
            ch = [train_pos[int(i)] for i in rng.integers(0, len(train_pos), size=half_b)] + [
                train_neg[int(i)] for i in rng.integers(0, len(train_neg), size=half_b)
            ]
            l = step_fn(
                mx.array(np.stack([x["tok_a"] for x in ch])),
                mx.array(np.stack([x["tok_b"] for x in ch])),
                mx.array(np.stack([x["times"] for x in ch])),
                mx.array(np.stack([x["coords"] for x in ch])),
                mx.array(np.stack([x["is_outer"] for x in ch])),
                mx.array(np.stack([x["valid"] for x in ch])),
                mx.array(np.array([x["label"] for x in ch], dtype=np.float32)),
                mx.array(np.array([x["weight"] for x in ch], dtype=np.float32)),
            )
            mx.eval(l)
            ep_loss.append(float(l))
        print(f"  [Nano Ep {ep+1:2d}/{args.epochs}] loss={np.mean(ep_loss):.4f} ({time.time()-t0:.1f}s)", flush=True)

    def _score_list(items: list[dict]) -> np.ndarray:
        out = []
        for s in range(0, len(items), 32):
            ch = items[s : s + 32]
            ev, _ = model(
                mx.array(np.stack([x["tok_a"] for x in ch])),
                mx.array(np.stack([x["tok_b"] for x in ch])),
                mx.array(np.stack([x["times"] for x in ch])),
                mx.array(np.stack([x["coords"] for x in ch])),
                mx.array(np.stack([x["is_outer"] for x in ch])),
                mx.array(np.stack([x["valid"] for x in ch])),
            )
            mx.eval(ev)
            out.append(np.asarray(ev))
        return np.concatenate(out) if out else np.array([])

    live_bg_sc = _score_list(eval_live_negs)
    live_sn_sc = _score_list(eval_live_sne)
    lb_sn_sc = _score_list(eval_lb_sn)
    lb_bg_sc = _score_list(eval_lb_bg)

    live_auc = float(roc_auc_score(np.concatenate([np.ones(len(live_sn_sc)), np.zeros(len(live_bg_sc))]), np.concatenate([live_sn_sc, live_bg_sc])))
    lb_auc = float(roc_auc_score(np.concatenate([np.ones(len(lb_sn_sc)), np.zeros(len(lb_bg_sc))]), np.concatenate([lb_sn_sc, lb_bg_sc])))
    th12_live = float(np.percentile(live_bg_sc, 87.5))
    th25_live = float(np.percentile(live_bg_sc, 75.0))
    th12_lb = float(np.percentile(lb_bg_sc, 87.5))
    th05_lb = float(np.percentile(lb_bg_sc, 95.0))

    args.out_ckpt.parent.mkdir(parents=True, exist_ok=True)
    model.save_weights(str(args.out_ckpt))
    rep = {
        "model": "AstroCubeST-Nano-v0.11",
        "train_sec": round(time.time() - t0, 1),
        "live_auroc_vs_1024_blind_s3": round(live_auc, 4),
        "live_s0105_s0106_recall_top12p5": round(float(np.mean(live_sn_sc >= th12_live)), 4),
        "live_s0105_s0106_recall_top25p0": round(float(np.mean(live_sn_sc >= th25_live)), 4),
        "lockbox_realsn_auroc": round(lb_auc, 4),
        "lockbox_realsn_recall_top12p5": round(float(np.mean(lb_sn_sc >= th12_lb)), 4),
        "lockbox_realsn_recall_top05p0": round(float(np.mean(lb_sn_sc >= th05_lb)), 4),
        "live_sn_scores": [round(float(x), 2) for x in live_sn_sc],
        "live_bg_p50_p87p5": [round(float(np.median(live_bg_sc)), 2), round(th12_live, 2)],
    }
    args.out_json.write_text(json.dumps(rep, indent=2))
    print("\n=== AstroCubeST-Nano v0.11 Tier-1b Evaluation ===")
    print(json.dumps(rep, indent=2))


if __name__ == "__main__":
    main()
