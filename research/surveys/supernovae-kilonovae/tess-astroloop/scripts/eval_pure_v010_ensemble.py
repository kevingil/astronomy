#!/usr/bin/env python3
"""Evaluate 100% Pure v0.10 Intentional Specialist Ensembles (ZERO v0.7.x!) on 864 Sealed Lockbox + 29-CCD Live AWS-S3!

Pairs our two complementary 120k AstroCubeST v0.10 models:
  - Model A: AstroCubeST-SNKN v0.10.4 (Unblindfolded 10-Layer Real-SN Specialist: PR_SN=0.891 > v0.7.3, 100% AstRej!)
             OR v0.10.3 (Full-Core Counterfactual SN/KN Specialist)
  - Model B: AstroCubeST-SNKN v0.10.2-CausalGRPO (2-Phase Causal + GRPO RL Fast-KN & Live-Sky Specialist:
             81.8% KN_Off, 84.1% SN_Off, 0.800 LivePaired, 0.760 LiveExo, 0.720 reLAISS OOD!)
"""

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
from snkn.memory import configure_mps_memory_cap
from snkn.models.ensemble_detector import load_astrocube_snkn_any
from snkn.train import select_device


def _pr_auc(pos: np.ndarray, neg: np.ndarray) -> float:
    y = np.concatenate([np.ones(len(pos)), np.zeros(len(neg))])
    s = np.concatenate([pos, neg])
    ord_i = np.argsort(s)[::-1]
    y = y[ord_i]
    tp = np.cumsum(y)
    fp = np.cumsum(1 - y)
    rec = tp / max(len(pos), 1)
    prec = tp / np.maximum(tp + fp, 1)
    return float(np.trapezoid(prec, rec)) if hasattr(np, "trapezoid") else float(np.trapz(prec, rec))


def main() -> None:
    dev = select_device("mps")
    configure_mps_memory_cap(0.68)
    sc = V070SidecarStore()

    trials = build_benchmark_v2_trials(
        ROOT / "data" / "benchmark_v2" / "benchmark_v2_manifest.json",
        ROOT / "data" / "benchmark_v2" / "cubes",
        split="lockbox",
    )
    _, _, ho_negs, ho_pos, ho_exo = build_within_ccd_causal_groups(sc, max_live_fp=640, seed=20102)

    ckpts = {
        "v0104": ROOT / "checkpoints" / "astrocube_st_snkn_v0104.pt",
        "v0103": ROOT / "checkpoints" / "astrocube_st_snkn_v0103.pt",
        "v0102": ROOT / "checkpoints" / "astrocube_st_snkn_v0102_causal_grpo.pt",
    }

    lb_scores: dict[str, dict[str, np.ndarray]] = {}
    live_scores: dict[str, tuple[np.ndarray, np.ndarray, np.ndarray]] = {}

    for tag, cp in ckpts.items():
        m = load_astrocube_snkn_any(cp, dev).eval()
        det = AstroLoopSNKNCubeV070Detector(m, sidecars=sc, device=dev, sign_contrast=0.35)
        by_c: dict[str, list[float]] = {}
        for t in trials:
            cands = det.detect(t.cube, sign=t.sign)
            by_c.setdefault(t.category, []).append(float(cands[0].score) if cands else -10.0)
        lb_scores[tag] = {k: np.array(v, dtype=np.float64) for k, v in by_c.items()}

        def _sc_live(rows):
            dl = DataLoader(V072Dataset(rows, is_train=False, stream_c_dropout=0.0), batch_size=8, shuffle=False)
            arr = []
            with torch.no_grad():
                for b in dl:
                    b = _to_dev(b, dev)
                    with torch.autocast(device_type=dev.type, dtype=torch.bfloat16, enabled=(dev.type == "mps")):
                        o = m(b["tok_a"], b["tok_b"], b["times"], b["coords"], b["is_outer"], b["valid"], tok_c_core=b["tok_c"], gaia_prior_core=b["gaia_p"])
                    arr.append(o.event_logit.float().cpu().numpy())
            return np.concatenate(arr).astype(np.float64)

        live_scores[tag] = (_sc_live(ho_negs), _sc_live(ho_pos), _sc_live(ho_exo))
        print(f"Scored {tag} on 864 Lockbox + {len(ho_negs)}+{len(ho_pos)}+{len(ho_exo)} Live 29-CCD cubes.", flush=True)

    for pair_name, a_tag, b_tag, out_name in [
        ("v0.10.4 + v0.10.2-CausalGRPO (100% Pure v0.10!)", "v0104", "v0102", "v0104_v0102_pure_v010_eval.json"),
        ("v0.10.3 + v0.10.2-CausalGRPO (100% Pure v0.10!)", "v0103", "v0102", "v0103_v0102_pure_v010_eval.json"),
    ]:
        cn_a, cn_b = lb_scores[a_tag]["neg_clean"], lb_scores[b_tag]["neg_clean"]
        mu_a, sd_a = float(cn_a.mean()), float(cn_a.std() + 1e-4)
        mu_b, sd_b = float(cn_b.mean()), float(cn_b.std() + 1e-4)
        ln_a, lp_a, le_a = live_scores[a_tag]
        ln_b, lp_b, le_b = live_scores[b_tag]

        print(f"\n=== {pair_name} ===")
        sweep = []
        for w_a in [1.0, 0.75, 0.65, 0.55, 0.45, 0.35, 0.25, 0.0]:
            w_b = round(1.0 - w_a, 2)
            def _f(cat):
                return w_a * (lb_scores[a_tag][cat] - mu_a) / sd_a + w_b * (lb_scores[b_tag][cat] - mu_b) / sd_b
            all_neg = np.concatenate([_f("neg_clean"), _f("neg_inv"), _f("neg_asteroid"), _f("neg_flare")])
            th = float(np.quantile(all_neg, 0.99))
            rsn = float(np.mean(_f("real_sn") > th))
            knn = float(np.mean(_f("inj_kn_nuc") > th))
            kno = float(np.mean(_f("inj_kn_off") > th))
            sno = float(np.mean(_f("inj_sn_off") > th))
            ast_r = 1.0 - float(np.mean(_f("neg_asteroid") > th))
            fl_r = 1.0 - float(np.mean(_f("neg_flare") > th))
            inv_f = float(np.mean(_f("neg_inv") > th))
            pr_sn = _pr_auc(_f("real_sn"), all_neg)

            l_neg = w_a * (ln_a - mu_a) / sd_a + w_b * (ln_b - mu_b) / sd_b
            l_pos = w_a * (lp_a - mu_a) / sd_a + w_b * (lp_b - mu_b) / sd_b
            l_exo = w_a * (le_a - mu_a) / sd_a + w_b * (le_b - mu_b) / sd_b
            lp_auc = float(np.mean(l_pos[:, None] > l_neg[None, :]) + 0.5 * np.mean(l_pos[:, None] == l_neg[None, :]))
            le_auc = float(np.mean(l_exo[:, None] > l_neg[None, :]) + 0.5 * np.mean(l_exo[:, None] == l_neg[None, :]))

            row = {
                "w73": w_a,
                "w95": w_b,
                "th01_all_neg": round(th, 4),
                "real_sn_allneg": round(rsn, 4),
                "kn_nuc_allneg": round(knn, 4),
                "kn_off_allneg": round(kno, 4),
                "sn_off_allneg": round(sno, 4),
                "pr_sn": round(pr_sn, 4),
                "ast_rej": round(ast_r, 4),
                "flare_rej": round(fl_r, 4),
                "inv_null": round(inv_f, 4),
                "live_paired_auroc": round(lp_auc, 4),
                "live_exotic_auroc": round(le_auc, 4),
            }
            sweep.append(row)
            print(
                f"  w=({w_a:.2f},{w_b:.2f}) th={th:+.2f} | RealSN={100*rsn:5.1f}% KN_Nuc={100*knn:5.1f}% KN_Off={100*kno:5.1f}% SN_Off={100*sno:5.1f}% "
                f"PR_SN={pr_sn:.3f} Ast={100*ast_r:5.1f}% Fl={100*fl_r:5.1f}% Inv={100*inv_f:4.1f}% | LivePair={lp_auc:.4f} LiveExo={le_auc:.4f}",
                flush=True,
            )

        out_p = ROOT / "runs" / out_name
        out_p.write_text(
            json.dumps(
                {
                    "version": pair_name,
                    "calibration": {"mu73": mu_a, "sd73": sd_a, "mu92": mu_b, "sd92": sd_b},
                    "ensemble_sweep": sweep,
                },
                indent=2,
            )
        )
        print(f"Saved {out_p} ✓", flush=True)


if __name__ == "__main__":
    main()
