#!/usr/bin/env python3
"""Apples-to-Apples Calibration & Promotion Gate: v0.10.2-CausalGRPO vs v0.9.5-CausalGRPO vs v0.7.3/v0.7.6
across ALL 864 Sealed Lockbox Trials + Held-Out Live AWS-S3 Paired & Exotic Cubes!"""

from __future__ import annotations

import json
import sys
import warnings
from pathlib import Path

import numpy as np
import torch

warnings.filterwarnings("ignore")

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from scripts.eval_v076_v095_ensemble import _score_live_list, _score_lockbox, _sweep_pair
from scripts.train_causal_grpo_rlvr import build_within_ccd_causal_groups
from scripts.train_v070_snkn import V070SidecarStore
from snkn.benchmark import build_benchmark_v2_trials
from snkn.train import select_device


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
    _, _, ho_negs, ho_pos, ho_exo = build_within_ccd_causal_groups(sidecars, max_live_fp=700, seed=20102)

    ck73 = ROOT / "checkpoints" / "astroloop_snkn_cube_v073.pt"
    ck76 = ROOT / "checkpoints" / "astroloop_snkn_cube_v076_causal_grpo.pt"
    ck95 = ROOT / "checkpoints" / "astrocube_st_snkn_v095_causal_grpo.pt"
    ck102 = ROOT / "checkpoints" / "astrocube_st_snkn_v0102_causal_grpo.pt"

    print("Scoring 864 Sealed Lockbox trials + Held-Out Live AWS-S3 for v0.7.3, v0.7.6, v0.9.5, v0.10.2...", flush=True)
    s73 = _score_lockbox(ck73, trials, sidecars, device)
    s76 = _score_lockbox(ck76, trials, sidecars, device)
    s95 = _score_lockbox(ck95, trials, sidecars, device)
    s102 = _score_lockbox(ck102, trials, sidecars, device)

    l73_n, l73_p, l73_e = _score_live_list(ck73, ho_negs, device), _score_live_list(ck73, ho_pos, device), _score_live_list(ck73, ho_exo, device)
    l76_n, l76_p, l76_e = _score_live_list(ck76, ho_negs, device), _score_live_list(ck76, ho_pos, device), _score_live_list(ck76, ho_exo, device)
    l95_n, l95_p, l95_e = _score_live_list(ck95, ho_negs, device), _score_live_list(ck95, ho_pos, device), _score_live_list(ck95, ho_exo, device)
    l102_n, l102_p, l102_e = _score_live_list(ck102, ho_negs, device), _score_live_list(ck102, ho_pos, device), _score_live_list(ck102, ho_exo, device)

    res_73_102 = _sweep_pair("v0.7.3", s73, "v0.10.2-CausalGRPO", s102, cats, mags, l73_n, l73_p, l73_e, l102_n, l102_p, l102_e)
    res_76_102 = _sweep_pair("v0.7.6-CausalGRPO", s76, "v0.10.2-CausalGRPO", s102, cats, mags, l76_n, l76_p, l76_e, l102_n, l102_p, l102_e)
    res_95_102 = _sweep_pair("v0.9.5-CausalGRPO", s95, "v0.10.2-CausalGRPO", s102, cats, mags, l95_n, l95_p, l95_e, l102_n, l102_p, l102_e)

    (ROOT / "runs" / "v073_v0102_hybrid_ensemble_eval.json").write_text(json.dumps(res_73_102, indent=2))
    (ROOT / "runs" / "v076_v0102_hybrid_ensemble_eval.json").write_text(json.dumps(res_76_102, indent=2))
    (ROOT / "runs" / "v095_v0102_hybrid_ensemble_eval.json").write_text(json.dumps(res_95_102, indent=2))

    for res in [res_73_102, res_76_102, res_95_102]:
        print(f"\n=== {res['version']} ===", flush=True)
        for r in res["ensemble_sweep"]:
            print(
                f"  w=({r['w73']:.2f},{r['w95']:.2f}) th={r['th01_all_neg']:.3f} | "
                f"RealSN={100*r['real_sn_allneg']:5.1f}% KN_Off={100*r['kn_off_allneg']:5.1f}% "
                f"SN_Off={100*r['sn_off_allneg']:5.1f}% PR={r['pr_sn']:.3f} "
                f"Ast={100*r['ast_rej']:5.1f}% Fl={100*r['flare_rej']:5.1f}% Inv={100*r['inv_null']:3.1f}% | "
                f"LivePaired={r['live_paired_auroc']:.4f} LiveExo={r['live_exotic_auroc']:.4f}",
                flush=True,
            )


if __name__ == "__main__":
    main()
