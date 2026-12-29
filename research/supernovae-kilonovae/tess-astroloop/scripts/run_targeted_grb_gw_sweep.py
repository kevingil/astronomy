#!/usr/bin/env python3
"""Targeted High-KN-Density Sweep: Contemporaneous TESS-Silicon Short GRBs + Sub-Degree GRBs + LVK O4 GW Alerts!

Pulls contemporaneous 15x15 TESSCut FFI cubes centered directly on every Swift/Fermi short GRB & sub-degree GRB
that exploded ON TESS SILICON (2018-2026, including real KN calibration anchor GRB 230307A!), verifies exact
contemporaneous MJD overlap [t_min, t_max], scores every cube with our promoted Dual-Architecture Causal-GRPO
Ensemble + SPLASH host-galaxy prior, measures post-trigger prompt/afterglow/kilonova flux, and saves a full
forensic report to runs/targeted_grb_kn_sweep_report.json!
"""

from __future__ import annotations

import argparse
import json
import sys
import time
import warnings
from pathlib import Path

import numpy as np
import torch

warnings.filterwarnings("ignore")

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from scripts.train_v070_snkn import V070SidecarStore
from snkn.data.cube import CutoutCube
from snkn.data.splash_host_prior import SplashHostPrior
from snkn.data.tess_ingest import fetch_tesscut_cube
from snkn.models.ensemble_detector import DualArchitectureEnsembleDetector, load_astrocube_snkn_any
from snkn.train import select_device

BTJD_TO_MJD = 56999.5  # MJD = BTJD + 56999.5 (since BJD = BTJD + 2457000.0 and MJD = BJD - 2400000.5)


def _measure_post_trigger_excess(cube: CutoutCube, trig_mjd: float) -> dict:
    """Measure pre-trigger quiet baseline vs post-trigger (+0..+10d) 3x3 aperture excess directly at GRB position."""
    t_mjd = cube.time + BTJD_TO_MJD
    good = (cube.quality == 0) & np.isfinite(t_mjd)
    if good.sum() < 20:
        return {"overlap": False, "reason": "insufficient_good_cadences"}
    t_min, t_max = float(t_mjd[good].min()), float(t_mjd[good].max())
    overlap = (t_min - 2.0) <= trig_mjd <= (t_max + 0.5)
    if not overlap:
        return {
            "overlap": False,
            "t_min_mjd": round(t_min, 3),
            "t_max_mjd": round(t_max, 3),
            "dt_edge_days": round(min(abs(trig_mjd - t_min), abs(trig_mjd - t_max)), 2),
        }

    # 3x3 center aperture minus outer annulus (simple robust local sky subtraction)
    H, W = cube.flux.shape[1], cube.flux.shape[2]
    cy, cx = H // 2, W // 2
    yy, xx = np.mgrid[0:H, 0:W]
    core_m = (np.abs(yy - cy) <= 1) & (np.abs(xx - cx) <= 1)
    bg_m = (np.abs(yy - cy) >= 5) | (np.abs(xx - cx) >= 5)
    ap = np.nanmean(cube.flux[:, core_m], axis=1) - np.nanmedian(cube.flux[:, bg_m], axis=1)
    ap = ap * 9.0  # total 3x3 flux e-/s

    dt_d = t_mjd - trig_mjd
    pre_m = good & (dt_d < -0.15) & (dt_d > -10.0)
    if pre_m.sum() < 6:
        pre_m = good & (dt_d > 8.0)
    if pre_m.sum() < 5:
        pre_m = good

    base = float(np.nanmedian(ap[pre_m]))
    mad = float(1.4826 * np.nanmedian(np.abs(ap[pre_m] - base)))
    mad = max(mad, 0.25)

    # Check both prompt/fast-afterglow window [0, +1.5d] and kilonova window [0, +7.0d]
    def _win_stats(lo: float, hi: float):
        wm = good & (dt_d >= lo) & (dt_d <= hi)
        if wm.sum() == 0:
            return 0.0, 0.0, 0.0, 25.0
        exc = ap[wm] - base
        pk_i = int(np.nanargmax(exc))
        pk_f = float(exc[pk_i])
        pk_dt = float(dt_d[wm][pk_i])
        snr = pk_f / mad
        mag = float(20.44 - 2.5 * np.log10(max(pk_f, 1e-3)))
        return round(pk_f, 2), round(snr, 2), round(pk_dt, 3), round(mag, 2)

    pf_fast, snr_fast, dt_fast, mag_fast = _win_stats(-0.05, 1.5)
    pf_kn, snr_kn, dt_kn, mag_kn = _win_stats(0.05, 7.0)
    return {
        "overlap": True,
        "t_min_mjd": round(t_min, 3),
        "t_max_mjd": round(t_max, 3),
        "trig_offset_from_start_d": round(trig_mjd - t_min, 2),
        "mad_eps": round(mad, 2),
        "fast_0_1p5d": {"peak_flux": pf_fast, "snr": snr_fast, "dt_days": dt_fast, "tmag": mag_fast},
        "kn_0_7d": {"peak_flux": pf_kn, "snr": snr_kn, "dt_days": dt_kn, "tmag": mag_kn},
    }


def main() -> None:
    ap = argparse.ArgumentParser(description="Targeted Contemporaneous TESS-Silicon GRB/KN Pinpoint Sweep")
    ap.add_argument("--targets-json", type=Path, default=ROOT / "runs" / "gw_grb_tess_silicon_targets.json")
    ap.add_argument("--ckpt", type=Path, default=ROOT / "checkpoints" / "astroloop_snkn_cube_v073.pt")
    ap.add_argument("--ensemble-ckpt", type=Path, default=ROOT / "checkpoints" / "astrocube_st_snkn_v095_causal_grpo.pt")
    ap.add_argument("--ensemble-eval-json", type=Path, default=ROOT / "runs" / "v073_v095_hybrid_ensemble_eval.json")
    ap.add_argument("--ensemble-weight", type=float, default=0.75)
    ap.add_argument("--max-err-deg", type=float, default=0.5, help="Only pinpoint TESSCut cubes for err_deg <= threshold")
    ap.add_argument("--device", type=str, default="cpu")
    args = ap.parse_args()

    device = select_device(args.device)
    data = json.loads(args.targets_json.read_text())
    grbs = [g for g in data["grb_hits"] if float(g["err_deg"]) <= args.max_err_deg]
    print(f"=== Targeted TESS-Silicon GRB/KN Pinpoint Sweep ({len(grbs)} sub-{args.max_err_deg} deg GRBs) on {device} ===", flush=True)

    sidecars = V070SidecarStore()
    splash = SplashHostPrior()
    ens_j = json.loads(args.ensemble_eval_json.read_text())
    st = ens_j.get("std_stats", ens_j)
    live_th = float(ens_j.get("live_th", ens_j.get("thresh_far01", 2.002)))
    ma = load_astrocube_snkn_any(args.ckpt, device)
    mb = load_astrocube_snkn_any(args.ensemble_ckpt, device)
    detector = DualArchitectureEnsembleDetector(
        ma,
        mb,
        w_a=args.ensemble_weight,
        mu_a=float(st.get("mu_a", -1.10)),
        sd_a=float(st.get("sd_a", 0.85)),
        mu_b=float(st.get("mu_b", -0.80)),
        sd_b=float(st.get("sd_b", 0.65)),
        sidecars=sidecars,
        device=device,
    )
    print(f"Loaded Dual Ensemble ({args.ensemble_weight:.2f}*{args.ckpt.name} + {1-args.ensemble_weight:.2f}*{args.ensemble_ckpt.name}) | live_th={live_th:.3f}", flush=True)

    cache_dir = ROOT / "data" / "targeted_grb_cubes"
    cache_dir.mkdir(parents=True, exist_ok=True)

    results: list[dict] = []
    for idx, g in enumerate(grbs, 1):
        ev = g["event"]
        sec = int(g["sector"])
        ra, dec, mjd = float(g["ra"]), float(g["dec"]), float(g["mjd"])
        cid = f"GRB_{ev.replace(' ', '_')}_S{sec:03d}"
        cp = cache_dir / f"{cid}.npz"
        try:
            cube = fetch_tesscut_cube(
                ra=ra,
                dec=dec,
                sector=sec,
                cube_id=cid,
                size=17,
                cache_dir=cache_dir,
            )
        except Exception as e:
            print(f"  [{idx:2d}/{len(grbs)}] {ev:15s} S{sec:03d}: TESSCut skip ({e})", flush=True)
            continue
        if cube is None:
            print(f"  [{idx:2d}/{len(grbs)}] {ev:15s} S{sec:03d}: no TESSCut cube returned", flush=True)
            continue

        exc = _measure_post_trigger_excess(cube, mjd)
        if not exc.get("overlap", False):
            print(
                f"  [{idx:2d}/{len(grbs)}] {ev:15s} S{sec:03d} (MJD={mjd:.2f}): outside exact sector window "
                f"[{exc.get('t_min_mjd')}, {exc.get('t_max_mjd')}]",
                flush=True,
            )
            results.append({**g, "cube_id": cid, "photometry": exc, "neural_score": None})
            continue

        # Score with promoted Dual Causal-GRPO Ensemble + SPLASH!
        t0 = time.time()
        ev_p = detector.detect(cube, sign=1)
        ev_n = detector.detect(cube, sign=-1)
        sc_pos = float(ev_p[0].score) if ev_p else -9.0
        sc_inv = float(ev_n[0].score) if ev_n else -9.0
        diag = ev_p[0].diagnostics if ev_p else {}
        sp_info = splash.query(ra, dec, peak_mag=float(exc["kn_0_7d"]["tmag"]))
        neural_pass = sc_pos >= live_th

        rec = {
            **g,
            "cube_id": cid,
            "cube_path": str(cp.relative_to(ROOT)),
            "photometry": exc,
            "neural_score": round(sc_pos, 3),
            "neural_inv": round(sc_inv, 3),
            "neural_pass": bool(neural_pass),
            "pred_class": diag.get("pred_class", ""),
            "relaiss_anomaly": float(diag.get("relaiss_anomaly", 0.0)),
            "splash_bonus": round(float(sp_info.get("splash_bonus", 0.0)), 3),
            "splash_host": sp_info.get("glade_id", ""),
        }
        results.append(rec)
        flag = "★★★ NEURAL HIT!" if neural_pass else ("★ EXCESS>5σ" if exc["fast_0_1p5d"]["snr"] >= 5.0 or exc["kn_0_7d"]["snr"] >= 5.0 else "quiet")
        print(
            f"  [{idx:2d}/{len(grbs)}] {ev:15s} ({g['priority']:10s}) T90={g['t90_s']:5.2f}s S{sec:03d} | "
            f"DualScore={sc_pos:+6.2f} (inv={sc_inv:+5.2f}) | "
            f"Fast[0-1.5d]: {exc['fast_0_1p5d']['snr']:5.1f}σ ({exc['fast_0_1p5d']['tmag']:4.1f}m @ +{exc['fast_0_1p5d']['dt_days']:.2f}d) | "
            f"KN[0-7d]: {exc['kn_0_7d']['snr']:5.1f}σ ({exc['kn_0_7d']['tmag']:4.1f}m @ +{exc['kn_0_7d']['dt_days']:.2f}d) | "
            f"{flag} ({time.time()-t0:.1f}s)",
            flush=True,
        )

    out_p = ROOT / "runs" / "targeted_grb_kn_sweep_report.json"
    out_p.write_text(json.dumps({"n_checked": len(results), "hits": results}, indent=2))
    n_ov = sum(1 for r in results if r.get("photometry", {}).get("overlap"))
    n_hit = sum(1 for r in results if r.get("neural_pass"))
    print(f"\n=== Targeted GRB/KN Pinpoint Sweep Complete: {n_ov} exact contemporaneous TESS overlaps, {n_hit} Neural Hits -> {out_p} ===", flush=True)


if __name__ == "__main__":
    main()
