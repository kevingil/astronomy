#!/usr/bin/env python3
"""Verify AstroLoop-SNKN v0.6.1 + v0.7.0 3D Cube Ensemble on Sealed Lockbox-Bench v2 & 14 Audit SNe."""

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

from scripts.train_v070_snkn import AstroLoopSNKNCubeV070Detector, V070SidecarStore, load_v070_cube
from scripts.train_v071_snkn import load_v071_cube
from snkn.benchmark import build_benchmark_v2_trials, evaluate_detector
from snkn.data.cube import CandidateEvent, CutoutCube, load_cube_npz
from snkn.memory import configure_mps_memory_cap
from snkn.models.snkn_head import AstroLoopSNKNCubeDetector
from snkn.train import select_device


class V070EnsembleDetector:
    """Threshold-normalized 3D ensemble combining v0.6.1 Cube (81% KN) + v0.7.0 Cube (64% Real SN, 100% Ast, 8-cls)."""

    name = "astroloop_snkn_v070_ensemble"
    version = "0.7.0"

    def __init__(self, det61: AstroLoopSNKNCubeDetector, det70: AstroLoopSNKNCubeV070Detector, w70: float = 0.55):
        self.det61 = det61
        self.det70 = det70
        self.w70 = float(w70)
        self.th61 = 1.846
        self.th70 = 2.605

    def detect(self, cube: CutoutCube, sign: int = 1) -> list[CandidateEvent]:
        e61 = self.det61.detect(cube, sign=sign)
        e70 = self.det70.detect(cube, sign=sign)
        if not e61 and not e70:
            return []
        s61 = (e61[0].score / self.th61) if e61 else -5.0
        s70 = (e70[0].score / self.th70) if e70 else -5.0
        score = (1.0 - self.w70) * s61 + self.w70 * s70
        win = e70[0] if (e70 and s70 >= s61) else (e61[0] if e61 else e70[0])
        diag = dict(win.diagnostics)
        diag["s61_norm"] = round(s61, 3)
        diag["s70_norm"] = round(s70, 3)
        if e70:
            diag["pred_class"] = e70[0].diagnostics.get("pred_class", "")
            diag["est_mag_nn"] = e70[0].diagnostics.get("est_mag_nn", 0.0)
        return [
            CandidateEvent(
                cube_id=win.cube_id,
                score=float(score),
                t_peak=win.t_peak,
                t_start=win.t_start,
                duration_days=win.duration_days,
                peak_flux_eps=win.peak_flux_eps,
                peak_mag=win.peak_mag,
                track=e70[0].track if e70 else win.track,
                x_px=win.x_px,
                y_px=win.y_px,
                offset_arcsec=win.offset_arcsec,
                diagnostics=diag,
            )
        ]


def main() -> None:
    device = select_device("mps")
    if device.type == "mps":
        configure_mps_memory_cap(0.68)

    m61 = load_v071_cube(ROOT / "checkpoints" / "astroloop_snkn_cube_v061.pt", device)
    m70 = load_v070_cube(ROOT / "checkpoints" / "astroloop_snkn_cube_v070.pt", device)
    det61 = AstroLoopSNKNCubeDetector(m61, device=device, sign_contrast=0.35)
    det70 = AstroLoopSNKNCubeV070Detector(m70, sidecars=V070SidecarStore(), device=device, sign_contrast=0.35)
    ens = V070EnsembleDetector(det61, det70, w70=0.55)

    trials = build_benchmark_v2_trials(
        ROOT / "data" / "benchmark_v2" / "benchmark_v2_manifest.json",
        ROOT / "data" / "benchmark_v2" / "cubes",
        split="lockbox",
    )
    r_ens = evaluate_detector(ens, trials)
    print(
        f"=== v0.6.1+v0.7.0 3D Ensemble (Lockbox 864 trials) ===\n"
        f"  th01={r_ens['thresh_far01']:.3f} | RealSN={r_ens['real_sn_recall_far01']:.3f} {r_ens['real_sn_ci95']} "
        f"| Bright={r_ens['real_sn_bright_le17p5']:.3f} | KN_Nuc={r_ens['kn_nuc_recall_far01']:.3f} | KN_Off={r_ens['kn_off_recall_far01']:.3f} {r_ens['kn_off_ci95']} "
        f"| SN_Nuc={r_ens['sn_nuc_recall_far01']:.3f} | SN_Off={r_ens['sn_off_recall_far01']:.3f} "
        f"| PR_SN={r_ens['pr_auc']['real_sn']:.3f} | PR_KNOff={r_ens['pr_auc']['kn_off']:.3f} "
        f"| AstRej={r_ens['asteroid_rej']:.3f} | FlRej={r_ens['flare_rej']:.3f} | InvNull={r_ens['inv_null_far01']:.3f} | {r_ens['elapsed_sec']}s",
        flush=True,
    )

    m_ft = json.loads((ROOT / "data" / "v071_finetune" / "v071_finetune_manifest.json").read_text())
    th = r_ens["thresh_far01"]
    aud = []
    for rec in sorted(m_ft.get("audit_sne", []), key=lambda x: x["meta"]["mag"]):
        c = load_cube_npz(ROOT / rec["path"])
        if c is None:
            continue
        ev = ens.detect(c, sign=1)
        sc = ev[0].score if ev else -99.0
        caught = bool(sc >= th)
        cls_nm = ev[0].diagnostics.get("pred_class", "") if ev else ""
        aud.append({"sn_name": rec["meta"]["sn_name"], "mag": rec["meta"]["mag"], "score": round(sc, 3), "caught": caught, "cls": cls_nm})
        print(f"  {rec['meta']['sn_name']:12s} ({rec['meta']['mag']:5.2f}m) | ens={sc:+6.3f} (th={th:.3f}, cls={cls_nm}) | {'CAUGHT ✓' if caught else 'missed'}", flush=True)
    n_c = sum(1 for a in aud if a["caught"])
    nb = [a for a in aud if a["mag"] <= 17.5]
    n_bc = sum(1 for a in nb if a["caught"])
    print(f"  => Ensemble Blind Audit @ 1% FAR: ALL={n_c}/{len(aud)} ({100*n_c/max(len(aud),1):.1f}%) | Bright<=17.5={n_bc}/{len(nb)} ({100*n_bc/max(len(nb),1):.1f}%)", flush=True)

    out_p = ROOT / "runs" / "v070_ensemble_eval.json"
    out_p.write_text(json.dumps({"lockbox_ensemble": r_ens, "audit_ensemble": aud}, indent=2))
    print(f"Saved -> {out_p}", flush=True)


if __name__ == "__main__":
    main()
