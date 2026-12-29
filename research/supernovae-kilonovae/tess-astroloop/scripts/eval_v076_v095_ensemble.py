#!/usr/bin/env python3
"""Evaluate & Calibrate Dual-Architecture Ensembles: (v0.7.3, v0.7.6-CausalGRPO, v0.9.5-CausalGRPO)
across BOTH the 864-trial Sealed Lockbox AND Held-Out Live AWS-S3 Paired Cubes!"""

from __future__ import annotations

import json
import sys
import warnings
from pathlib import Path

import numpy as np
import torch
from torch.utils.data import DataLoader

warnings.filterwarnings("ignore")

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from scripts.train_causal_grpo_rlvr import _to_dev, build_within_ccd_causal_groups
from scripts.train_v070_snkn import AstroLoopSNKNCubeV070Detector, V070SidecarStore
from scripts.train_v072_snkn import V072DihedralDataset as V072Dataset
from snkn.benchmark import build_benchmark_v2_trials
from snkn.models.ensemble_detector import load_astrocube_snkn_any
from snkn.train import select_device


def _pr_auc(pos: np.ndarray, neg: np.ndarray) -> float:
    y = np.concatenate([np.ones(len(pos)), np.zeros(len(neg))])
    s = np.concatenate([pos, neg])
    order = np.argsort(-s)
    y = y[order]
    tp = np.cumsum(y)
    fp = np.cumsum(1.0 - y)
    rec = tp / max(len(pos), 1)
    prec = tp / np.maximum(tp + fp, 1.0)
    return float(np.trapezoid(prec, rec)) if hasattr(np, "trapezoid") else float(np.trapz(prec, rec))


def _auroc(pos: np.ndarray, neg: np.ndarray) -> float:
    return float(np.mean(pos[:, None] > neg[None, :]) + 0.5 * np.mean(pos[:, None] == neg[None, :]))


@torch.no_grad()
def _score_lockbox(ckpt: Path, trials, sidecars: V070SidecarStore, device: torch.device) -> np.ndarray:
    m = load_astrocube_snkn_any(ckpt, device)
    det = AstroLoopSNKNCubeV070Detector(m, sidecars=sidecars, device=device, sign_contrast=0.35)
    out = np.zeros(len(trials), dtype=np.float64)
    for i, tr in enumerate(trials):
        sgn = -1 if tr.category == "neg_inv" else 1
        evs = det.detect(tr.cube, sign=sgn)
        out[i] = float(evs[0].score) if evs else -10.0
    return out


@torch.no_grad()
def _score_live_list(ckpt: Path, samples: list[dict], device: torch.device) -> np.ndarray:
    m = load_astrocube_snkn_any(ckpt, device)
    dl = DataLoader(V072Dataset(samples, is_train=False, stream_c_dropout=0.0), batch_size=8, shuffle=False)
    scores = []
    for b in dl:
        b = _to_dev(b, device)
        with torch.autocast(device_type=device.type, dtype=torch.bfloat16, enabled=(device.type == "mps")):
            o = m(b["tok_a"], b["tok_b"], b["times"], b["coords"], b["is_outer"], b["valid"], tok_c_core=b["tok_c"], gaia_prior_core=b["gaia_p"])
        scores.append(o.event_logit.float().cpu().numpy())
    return np.concatenate(scores)


def _sweep_pair(name_a: str, sa: np.ndarray, name_b: str, sb: np.ndarray, cats: list[str], mags: np.ndarray, la_n, la_p, la_e, lb_n, lb_p, lb_e):
    clean_m = np.array([c == "neg_clean" for c in cats])
    all_neg_m = np.array([c.startswith("neg_") for c in cats])
    real_m = np.array([c == "real_sn" for c in cats])
    br_m = real_m & (mags <= 17.5)
    knn_m = np.array([c == "inj_kn_nuc" for c in cats])
    kno_m = np.array([c == "inj_kn_off" for c in cats])
    sno_m = np.array([c == "inj_sn_off" for c in cats])
    ast_m = np.array([c == "neg_asteroid" for c in cats])
    fl_m = np.array([c == "neg_flare" for c in cats])
    inv_m = np.array([c == "neg_inv" for c in cats])

    mu_a, sd_a = float(sa[clean_m].mean()), max(float(sa[clean_m].std()), 1e-4)
    mu_b, sd_b = float(sb[clean_m].mean()), max(float(sb[clean_m].std()), 1e-4)
    za, zb = (sa - mu_a) / sd_a, (sb - mu_b) / sd_b
    zla_n, zla_p, zla_e = (la_n - mu_a) / sd_a, (la_p - mu_a) / sd_a, (la_e - mu_a) / sd_a
    zlb_n, zlb_p, zlb_e = (lb_n - mu_b) / sd_b, (lb_p - mu_b) / sd_b, (lb_e - mu_b) / sd_b

    rows = []
    for wa in [1.0, 0.75, 0.65, 0.55, 0.45, 0.35, 0.0]:
        wb = round(1.0 - wa, 2)
        z = wa * za + wb * zb
        th = float(np.quantile(z[all_neg_m], 0.99))
        zl_n = wa * zla_n + wb * zlb_n
        zl_p = wa * zla_p + wb * zlb_p
        zl_e = wa * zla_e + wb * zlb_e
        rows.append(
            {
                "w73": wa,
                "w95": wb,
                "th01_all_neg": round(th, 4),
                "real_sn_allneg": round(float(np.mean(z[real_m] >= th)), 4),
                "bright_sn_allneg": round(float(np.mean(z[br_m] >= th)), 4),
                "kn_nuc_allneg": round(float(np.mean(z[knn_m] >= th)), 4),
                "kn_off_allneg": round(float(np.mean(z[kno_m] >= th)), 4),
                "sn_off_allneg": round(float(np.mean(z[sno_m] >= th)), 4),
                "pr_sn": round(_pr_auc(z[real_m], z[all_neg_m]), 4),
                "ast_rej": round(float(np.mean(z[ast_m] < th)), 4),
                "flare_rej": round(float(np.mean(z[fl_m] < th)), 4),
                "inv_null": round(float(np.mean(z[inv_m] >= th)), 4),
                "live_paired_auroc": round(_auroc(zl_p, zl_n), 4),
                "live_exotic_auroc": round(_auroc(zl_e, zl_n), 4),
            }
        )
    return {"version": f"{name_a} + {name_b}", "calibration": {"mu73": mu_a, "sd73": sd_a, "mu92": mu_b, "sd92": sd_b}, "ensemble_sweep": rows}


def main() -> None:
    device = select_device("mps")
    sidecars = V070SidecarStore()
    trials = build_benchmark_v2_trials(
        ROOT / "data" / "benchmark_v2" / "benchmark_v2_manifest.json",
        ROOT / "data" / "benchmark_v2" / "cubes",
        split="lockbox",
    )
    cats = [tr.category for tr in trials]
    mags = np.array([float(tr.meta.get("peak_mag", tr.meta.get("mag", 99.0)) if getattr(tr, "meta", None) else 99.0) for tr in trials])

    _, _, ho_negs, ho_pos, ho_exo = build_within_ccd_causal_groups(sidecars, max_live_fp=640, seed=2095)

    ck73 = ROOT / "checkpoints" / "astroloop_snkn_cube_v073.pt"
    ck76 = ROOT / "checkpoints" / "astroloop_snkn_cube_v076_causal_grpo.pt"
    ck95 = ROOT / "checkpoints" / "astrocube_st_snkn_v095_causal_grpo.pt"

    print("Scoring Sealed Lockbox (864 trials) + Held-Out Live AWS-S3 (230 cubes) for v0.7.3, v0.7.6, v0.9.5...", flush=True)
    s73, s76, s95 = _score_lockbox(ck73, trials, sidecars, device), _score_lockbox(ck76, trials, sidecars, device), _score_lockbox(ck95, trials, sidecars, device)
    l73_n, l73_p, l73_e = _score_live_list(ck73, ho_negs, device), _score_live_list(ck73, ho_pos, device), _score_live_list(ck73, ho_exo, device)
    l76_n, l76_p, l76_e = _score_live_list(ck76, ho_negs, device), _score_live_list(ck76, ho_pos, device), _score_live_list(ck76, ho_exo, device)
    l95_n, l95_p, l95_e = _score_live_list(ck95, ho_negs, device), _score_live_list(ck95, ho_pos, device), _score_live_list(ck95, ho_exo, device)

    res_73_95 = _sweep_pair("v0.7.3", s73, "v0.9.5-CausalGRPO", s95, cats, mags, l73_n, l73_p, l73_e, l95_n, l95_p, l95_e)
    res_73_76 = _sweep_pair("v0.7.3", s73, "v0.7.6-CausalGRPO", s76, cats, mags, l73_n, l73_p, l73_e, l76_n, l76_p, l76_e)
    res_76_95 = _sweep_pair("v0.7.6-CausalGRPO", s76, "v0.9.5-CausalGRPO", s95, cats, mags, l76_n, l76_p, l76_e, l95_n, l95_p, l95_e)

    (ROOT / "runs" / "v073_v076_hybrid_ensemble_eval.json").write_text(json.dumps(res_73_76, indent=2))
    (ROOT / "runs" / "v076_v095_hybrid_ensemble_eval.json").write_text(json.dumps(res_76_95, indent=2))
    (ROOT / "runs" / "v073_v095_hybrid_ensemble_eval.json").write_text(json.dumps(res_73_95, indent=2))

    for res in [res_73_95, res_73_76, res_76_95]:
        print(f"\n=== {res['version']} ===", flush=True)
        for r in res["ensemble_sweep"]:
            print(
                f"  w=({r['w73']:.2f},{r['w95']:.2f}) th={r['th01_all_neg']:.3f} | "
                f"RealSN={100*r['real_sn_allneg']:5.1f}% Br={100*r['bright_sn_allneg']:4.1f}% "
                f"KN_Off={100*r['kn_off_allneg']:5.1f}% SN_Off={100*r['sn_off_allneg']:5.1f}% PR={r['pr_sn']:.3f} "
                f"Ast={100*r['ast_rej']:5.1f}% Inv={100*r['inv_null']:3.1f}% | "
                f"LivePaired={r['live_paired_auroc']:.4f} LiveExo={r['live_exotic_auroc']:.4f}",
                flush=True,
            )


if __name__ == "__main__":
    main()
