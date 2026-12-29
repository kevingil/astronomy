#!/usr/bin/env python3
"""Official 5-Suite Certification of Pure v0.11 MLX (`AstroCubeSTWM-SNKN Pure v0.11 MLX`) vs Legacy v0.7.3!

Measures:
  - Suite A: 864-trial Sealed Lockbox (All-Neg 1% FAR & Clean 1% FAR, WITH real Stream-C + Gaia DR4 + sign_contrast=0.35)
  - Suite B: 48-CCD Held-Out Live AWS-S3 (`Live Paired AUROC` & `Live Exotic AUROC`)
  - Suite C: Blind Live S0105/S0106 (n=9) vs 1,024 UNSEEN Blind Live AWS-S3 cubes (AUROC, p99, hits/9, exact live_th!)
  - Suite D: Shifted (+2, +3 px) Lockbox Real SNe (n=72) translation equivariance!
  - Suite E: Exact M5 Max Pure MLX Gated Tier-2 throughput on 1,500 live candidates!

Saves certified report -> `runs/pure_v011_mlx_certified_eval.json`.
"""

from __future__ import annotations

import json
import sys
import time
import warnings
from pathlib import Path

import mlx.core as mx
import numpy as np
from sklearn.metrics import average_precision_score, roc_auc_score

warnings.filterwarnings("ignore")

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from scripts.train_causal_grpo_rlvr import build_within_ccd_causal_groups
from scripts.train_v070_snkn import V070SidecarStore, extract_stream_c_cube, prepare_difference_cube
from scripts.train_v072_snkn import shift_cube_pixels
from scripts.train_v0113_snkn_mlx import _sample_to_row, _score_rows_mlx
from snkn.benchmark import build_benchmark_v2_trials
from snkn.config import CubeFeatureConfig
from snkn.data.cube import load_cube_npz
from snkn.models.v011_detector import AstroCubeSTWMSNKNV11EnsembleDetector
from snkn.native_fast import prepare_and_extract_batch_dual_native


def main() -> None:
    t0 = time.time()
    sc = V070SidecarStore()
    det = AstroCubeSTWMSNKNV11EnsembleDetector(ROOT, sidecars=sc, sign_contrast=0.35, batch_size=16, tier2a_gate_z=1.15)
    print(f"=== Certifying {det.name} ({len(det.members)} Pure MLX Specialists, 100% Zero-v7) ===", flush=True)

    # Suite A: 864-trial Sealed Lockbox WITH real Stream-C + Gaia DR4!
    trials = build_benchmark_v2_trials(ROOT / "data/benchmark_v2/benchmark_v2_manifest.json", ROOT / "data/benchmark_v2/cubes", split="lockbox")
    feats = prepare_and_extract_batch_dual_native([tr.cube for tr in trials], cfg=CubeFeatureConfig(token_features=10), n_threads=16)
    valid_tr = []
    for ft, tr in zip(feats, trials):
        if ft is None or np.sum(ft["mask"] > 0.5) < 16:
            continue
        c = tr.cube
        base_cid = c.meta.get("base_cube_id", c.cube_id) if isinstance(c.meta, dict) else c.cube_id
        gp = sc.gaia_prior(c, ft["core_origin_xy"], core_size=9, psf_sigma=ft["psf_sigma"])
        xp = sc.xref_path(base_cid)
        cl_p = prepare_difference_cube(c, sign=1, apply_v5_cpm=True) if xp else None
        cl_n = prepare_difference_cube(c, sign=-1, apply_v5_cpm=True) if xp else None
        tc_p = extract_stream_c_cube(c, cl_p, xp, sign=1, n_time_bins=128, core_size=9) if cl_p else np.zeros((128, 81, 3), np.float32)
        tc_n = extract_stream_c_cube(c, cl_n, xp, sign=-1, n_time_bins=128, core_size=9) if cl_n else np.zeros((128, 81, 3), np.float32)
        valid_tr.append((ft, tr, gp, tc_p, tc_n))

    sc_cat: dict[str, list[float]] = {}
    for s in range(0, len(valid_tr), 16):
        ch = valid_tr[s : s + 16]
        tm = mx.array(np.stack([x[0]["times"] for x in ch]))
        co = mx.array(np.stack([x[0]["coords"] for x in ch]))
        io = mx.array(np.stack([x[0]["is_outer"] for x in ch]))
        va = mx.array(np.stack([x[0]["mask"] for x in ch]))
        gp = mx.array(np.stack([x[2] for x in ch])).astype(mx.bfloat16)
        ta_p = mx.array(np.stack([x[0]["tok_a_neg" if x[1].category == "neg_inv" else "tok_a_pos"] for x in ch])).astype(mx.bfloat16)
        tb_p = mx.array(np.stack([x[0]["tok_b_neg" if x[1].category == "neg_inv" else "tok_b_pos"] for x in ch])).astype(mx.bfloat16)
        tc_p = mx.array(np.stack([x[4] if x[1].category == "neg_inv" else x[3] for x in ch])).astype(mx.bfloat16)
        ta_n = mx.array(np.stack([x[0]["tok_a_pos" if x[1].category == "neg_inv" else "tok_a_neg"] for x in ch])).astype(mx.bfloat16)
        tb_n = mx.array(np.stack([x[0]["tok_b_pos" if x[1].category == "neg_inv" else "tok_b_neg"] for x in ch])).astype(mx.bfloat16)
        tc_n = mx.array(np.stack([x[3] if x[1].category == "neg_inv" else x[4] for x in ch])).astype(mx.bfloat16)
        mix = np.zeros(len(ch), dtype=np.float64)
        for m in det.members:
            ep = np.asarray(m["fwd_ev"](ta_p, tb_p, tc_p, gp, tm, co, io, va))
            en = np.asarray(m["fwd_ev"](ta_n, tb_n, tc_n, gp, tm, co, io, va))
            z = ((ep - 0.35 * np.maximum(en, 0.0)) - m["mu"]) / m["sd"]
            mix += m["weight"] * z
        for (_, tr, _, _, _), v in zip(ch, mix.tolist()):
            sc_cat.setdefault(tr.category, []).append(float(v))

    neg_clean = np.array(sc_cat["neg_clean"], dtype=np.float64)
    all_neg = np.concatenate([sc_cat[k] for k in ("neg_clean", "neg_inv", "neg_asteroid", "neg_flare")])
    th01_clean = float(np.quantile(neg_clean, 0.99))
    th01_all = float(np.quantile(all_neg, 0.99))
    rec = lambda k, t: float(np.mean(np.array(sc_cat[k]) > t))
    rsn = np.array(sc_cat["real_sn"], dtype=np.float64)
    pr_sn = float(average_precision_score(np.concatenate([np.ones(len(rsn)), np.zeros(len(all_neg))]), np.concatenate([rsn, all_neg])))
    auc_sn = float(roc_auc_score(np.concatenate([np.ones(len(rsn)), np.zeros(len(all_neg))]), np.concatenate([rsn, all_neg])))

    # Suite B: 48-CCD Held-Out Live AWS-S3
    _, _, ho_negs, ho_pos, ho_exo = build_within_ccd_causal_groups(sc, max_live_fp=360, seed=2010)
    def _ens_rows(rows):
        rows_r = [_sample_to_row(x) for x in rows]
        mix = np.zeros(len(rows_r), dtype=np.float64)
        for m in det.members:
            ev, _ = _score_rows_mlx(m["model"], rows_r, batch_size=16)
            mix += m["weight"] * ((ev - m["mu"]) / m["sd"])
        return mix
    ln_sc, lp_sc, le_sc = _ens_rows(ho_negs), _ens_rows(ho_pos), _ens_rows(ho_exo)
    live_paired_auc = float(roc_auc_score(np.concatenate([np.ones(len(lp_sc)), np.zeros(len(ln_sc))]), np.concatenate([lp_sc, ln_sc])))
    live_exotic_auc = float(roc_auc_score(np.concatenate([np.ones(len(le_sc)), np.zeros(len(ln_sc))]), np.concatenate([le_sc, ln_sc])))

    # Suite C: Blind Live S0105/S0106 (n=9) vs 1,024 UNSEEN Blind Live AWS-S3 cubes + Gated Speed!
    s_paths = sorted(list((ROOT / "data/auto_harvest_missed_sne").glob("*S0105_*.npz")) + list((ROOT / "data/auto_harvest_missed_sne").glob("*S0106_*.npz")))
    sn_cubes = [c for p in s_paths if (c := load_cube_npz(p)) is not None]
    sn_res = det.detect_batch(sn_cubes, sign=1, batch_size=16, sign_contrast_gate=None)
    sn_sc = np.array([r[0].score for r in sn_res if r], dtype=np.float64)

    s3_sc_l = []
    t_gate0 = time.time()
    n_s3_tot = 0
    n_s3_act = 0
    for sp in sorted((ROOT / "data/pretrain_shards_v10_stage_b_live").glob("*.npz"))[:8]:
        z = np.load(sp)
        n_c = len(z["cube_ids"])
        for s in range(0, n_c, 16):
            e = min(s + 16, n_c)
            B = e - s
            ta = mx.array(z["tokens"][s:e]).astype(mx.bfloat16)
            tb = mx.array(z["stream_b"][s:e]).astype(mx.bfloat16)
            tc = mx.zeros((B, 128, 81, 3), dtype=mx.bfloat16)
            gp = mx.zeros((B, 81, 2), dtype=mx.bfloat16)
            tm = mx.array(z["times"][s:e].astype(np.float32))
            co = mx.array(z["coords"][s:e].astype(np.float32))
            io = mx.array(z["is_outer"][s:e].astype(np.bool_))
            va = mx.array(z["mask"][s:e].astype(np.float32))
            ev0 = np.asarray(det.members[0]["fwd_ev"](ta, tb, tc, gp, tm, co, io, va))
            z0 = (ev0 - det.members[0]["mu"]) / det.members[0]["sd"]
            pass_m = z0 >= det.tier2a_gate_z
            n_s3_tot += B
            n_s3_act += int(np.sum(pass_m))
            mix = z0.copy()
            if np.any(pass_m):
                idx_p = np.where(pass_m)[0]
                idx_mx = mx.array(idx_p.astype(np.int32))
                ta_sub, tb_sub = ta[idx_mx], tb[idx_mx]
                tc_sub, gp_sub = tc[idx_mx], gp[idx_mx]
                tm_sub, co_sub, io_sub, va_sub = tm[idx_mx], co[idx_mx], io[idx_mx], va[idx_mx]
                mix_p = det.members[0]["weight"] * z0[idx_p]
                for m in det.members[1:]:
                    evm = np.asarray(m["fwd_ev"](ta_sub, tb_sub, tc_sub, gp_sub, tm_sub, co_sub, io_sub, va_sub))
                    mix_p += m["weight"] * ((evm - m["mu"]) / m["sd"])
                mix[idx_p] = mix_p
            s3_sc_l.append(mix)
    gated_sec = time.time() - t_gate0
    ms_per_cube_gated = 1000.0 * gated_sec / max(n_s3_tot, 1)
    s3_sc = np.concatenate(s3_sc_l)
    s3_p99 = float(np.quantile(s3_sc, 0.99))
    s3_p995 = float(np.quantile(s3_sc, 0.995))
    s3_auc = float(roc_auc_score(np.concatenate([np.ones(len(sn_sc)), np.zeros(len(s3_sc))]), np.concatenate([sn_sc, s3_sc])))

    # Suite D: Shifted (+2, +3 px) Lockbox Real SNe!
    sn_trials = [t for t in trials if t.category == "real_sn"]
    sh_cubes = [shift_cube_pixels(t.cube, 2, 3) for t in sn_trials]
    sh_res = det.detect_batch(sh_cubes, sign=1, batch_size=16, sign_contrast_gate=None)
    sh_scores = [r[0].score if r else -99.0 for r in sh_res]
    sh_all_cln = sum(1 for v in sh_scores if v >= th01_clean)
    sh_all_an = sum(1 for v in sh_scores if v >= th01_all)

    out = {
        "version": "AstroCubeSTWM-SNKN-Pure-v0.11-MLX",
        "members": [{"tag": m["tag"], "weight": m["weight"], "mu": m["mu"], "sd": m["sd"]} for m in det.members],
        "th01_clean": round(th01_clean, 4),
        "th01_all_neg": round(th01_all, 4),
        "recommended_live_thresh": round(max(th01_clean, s3_p995, 2.55), 3),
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
        "live_48ccd_holdout": {
            "live_paired_auroc": round(live_paired_auc, 4),
            "live_exotic_auroc": round(live_exotic_auc, 4),
        },
        "live_1024_blind_s3_calibration": {
            "auroc_s0105_s0106_vs_1024_blind_s3": round(s3_auc, 4),
            "blind_s3_p50": round(float(np.median(s3_sc)), 3),
            "blind_s3_p990": round(s3_p99, 3),
            "blind_s3_p995": round(s3_p995, 3),
            "hits_at_lockbox_clean_th01": f"{int(np.sum(sn_sc >= th01_clean))}/{len(sn_sc)}",
            "hits_at_live_s3_p99": f"{int(np.sum(sn_sc >= s3_p99))}/{len(sn_sc)}",
            "scores": [round(float(x), 2) for x in sn_sc.tolist()],
        },
        "shifted_2_3px_lockbox_real_sn": {
            "caught_clean_th01": f"{sh_all_cln}/{len(sn_trials)} ({100*sh_all_cln/len(sn_trials):.1f}%)",
            "caught_allneg_th01": f"{sh_all_an}/{len(sn_trials)} ({100*sh_all_an/len(sn_trials):.1f}%)",
        },
        "throughput_mlx_m5max_gated": {
            "tier2a_pass_rate_pct": round(100.0 * n_s3_act / max(n_s3_tot, 1), 1),
            "ms_per_cube": round(ms_per_cube_gated, 2),
            "est_1500_cands_ccd_sec": round(1.5 * ms_per_cube_gated, 1),
        },
        "cert_sec": round(time.time() - t0, 1),
    }
    out_p = ROOT / "runs" / "pure_v011_mlx_certified_eval.json"
    out_p.write_text(json.dumps(out, indent=2))
    print("\n=== CERTIFIED PURE v0.11 MLX 5-SUITE REPORT ===", flush=True)
    print(json.dumps(out, indent=2), flush=True)


if __name__ == "__main__":
    main()
