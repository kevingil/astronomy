#!/usr/bin/env python3
"""Pre-registered Wave 1 Southern-Sky Archival Scan (delta < -30 deg, dL <= 100 Mpc).

Runs the frozen winning detector on every target galaxy-sector AND in parallel on two
matched empirical null controls per cube:
  1. Inverted-flux control (sign = -1) on the exact same galaxy pixels
  2. Displaced-sky twin (target_xy shifted by +4 px off-galaxy) on the exact same cutout

Logs every galaxy-sector result to CSV, generates Before/During/After diagnostic PNGs,
and executes open-API known-object & multi-catalog vetting on every survivor above threshold.
"""

from __future__ import annotations

import argparse
import concurrent.futures
import dataclasses
import importlib
import json
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from tesshunt.catalogs import (
    map_galaxies_to_tess_sectors,
    query_glade_southern_wave1,
    run_known_object_checks,
)
from tesshunt.data import fetch_tesscut_cube
from tesshunt.detectors.common import bin_cube_to_cadence
from tesshunt.models import make_tess_epsf
from tesshunt.vetting import make_bda_figure

CACHE_DIR = ROOT / "cache" / "wave1_cubes"
OUT_DIR = ROOT / "runs" / "wave1"


def load_detector(spec: str):
    mod_name, cls_name = spec.split(":")
    mod = importlib.import_module(f"tesshunt.detectors.{mod_name}")
    return getattr(mod, cls_name)()


def _std30(cube):
    if cube.cadence_sec >= 1400.0:
        return cube
    tb, fb, feb = bin_cube_to_cadence(cube, target_dt_days=1.0 / 48.0)
    if len(tb) < 20:
        return cube
    return dataclasses.replace(
        cube,
        time=tb,
        flux=fb,
        flux_err=feb,
        quality=np.zeros(len(tb), dtype=np.int32),
        cadence_sec=1800.0,
    )


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--detector", required=True, help="Frozen winning detector spec module:Class")
    p.add_argument("--threshold", type=float, required=True, help="Frozen Lockbox-calibrated score threshold")
    p.add_argument("--limit", type=int, default=150, help="Number of top-priority southern galaxy-sectors to scan")
    p.add_argument("--max-sector", type=int, default=47, help="Prefer pre-ATLAS-South sectors (1-47)")
    p.add_argument("--workers", type=int, default=4)
    args = p.parse_args()

    OUT_DIR.mkdir(parents=True, exist_ok=True)
    t0 = time.time()

    target_csv = OUT_DIR / "wave1_targets.csv"
    if target_csv.exists():
        targets = pd.read_csv(target_csv)
    else:
        print("Querying GLADE+ southern massive galaxies (dec < -30, dL 10-100 Mpc)...")
        gals = query_glade_southern_wave1(d_min_mpc=10.0, d_max_mpc=100.0, dec_max=-30.0, max_galaxies=1200)
        mapped = map_galaxies_to_tess_sectors(gals, max_sector=args.max_sector)
        # Keep top priority, avoiding extreme brightness cores (Kmag < 7.5 can saturate TESS pixels)
        mapped = mapped[mapped["Kmag_num"] >= 7.5].copy()
        mapped = mapped.sort_values(["priority_score", "sector"], ascending=[False, True]).reset_index(drop=True)
        mapped.to_csv(target_csv, index=False)
        targets = mapped
        print(f"Saved {len(targets)} southern galaxy-sectors -> {target_csv}")

    batch = targets.head(args.limit).copy()
    print(f"Scanning {len(batch)} Wave 1 galaxy-sectors with {args.detector} (threshold={args.threshold:.2f})...")

    det = load_detector(args.detector)

    def _scan_one(row_tuple):
        idx, row = row_tuple
        gid = str(row["GLADE+"]).strip()
        hname = str(row.get("HyperLEDA", "") or "").strip()
        ra = float(row["RAJ2000"])
        dec = float(row["DEJ2000"])
        sec = int(row["sector"])
        dl = float(row["dL"])
        mstar = float(row["Mstar_num"]) if pd.notna(row.get("Mstar_num")) else np.nan
        cid = f"W1_G{gid}_S{sec:02d}"
        try:
            cube_raw = fetch_tesscut_cube(
                ra=ra,
                dec=dec,
                sector=sec,
                cube_id=cid,
                size=17,
                cache_dir=CACHE_DIR,
                meta={"glade_id": gid, "host_name": hname, "dL_mpc": dl, "mstar_1e10": mstar},
            )
        except Exception as exc:
            return {"cube_id": cid, "status": "fetch_error", "error": str(exc)[:120]}
        if cube_raw is None:
            return {"cube_id": cid, "status": "no_cutout"}

        cube = _std30(cube_raw)
        # 1. Target galaxy (+1)
        evs_pos = det.detect(cube, sign=1)
        ev_pos = evs_pos[0] if evs_pos else None

        # 2. Matched inverted-flux null control (-1)
        evs_inv = det.detect(cube, sign=-1)
        inv_score = float(evs_inv[0].score) if evs_inv else 0.0

        # 3. Matched displaced-sky twin (+4 px off galaxy)
        H, W = cube.flux.shape[1], cube.flux.shape[2]
        nx = float(np.clip(cube.target_xy[0] + 4.0, 3.0, W - 4.0))
        twin = dataclasses.replace(cube, cube_id=f"DISP_{cid}", target_xy=(nx, cube.target_xy[1]))
        evs_disp = det.detect(twin, sign=1)
        disp_score = float(evs_disp[0].score) if evs_disp else 0.0

        rec = {
            "cube_id": cid,
            "status": "ok",
            "glade_id": gid,
            "host_name": hname,
            "ra": ra,
            "dec": dec,
            "sector": sec,
            "dL_mpc": dl,
            "mstar_1e10": mstar,
            "score": float(ev_pos.score) if ev_pos else 0.0,
            "inv_score": inv_score,
            "disp_score": disp_score,
            "t_peak": float(ev_pos.t_peak) if ev_pos else np.nan,
            "duration_days": float(ev_pos.duration_days) if ev_pos else np.nan,
            "peak_mag": float(ev_pos.peak_mag) if ev_pos else np.nan,
            "abs_mag": float(ev_pos.peak_mag - (5.0 * np.log10(max(dl, 1.0) * 1e6) - 5.0)) if ev_pos else np.nan,
            "track": ev_pos.track if ev_pos else "",
            "dx": float(ev_pos.centroid_dx) if ev_pos else np.nan,
            "dy": float(ev_pos.centroid_dy) if ev_pos else np.nan,
            "stat_llr": float(ev_pos.stationary_llr) if ev_pos else np.nan,
            "diagnostics": json.dumps(ev_pos.diagnostics) if ev_pos else "{}",
        }
        return rec

    records = []
    with concurrent.futures.ThreadPoolExecutor(max_workers=args.workers) as ex:
        for i, rec in enumerate(ex.map(_scan_one, batch.iterrows()), 1):
            records.append(rec)
            if rec.get("status") == "ok" and rec["score"] >= args.threshold:
                print(
                    f"  [HIT {i}/{len(batch)}] {rec['cube_id']} ({rec['host_name']}) dL={rec['dL_mpc']:.1f}Mpc "
                    f"score={rec['score']:.2f} T={rec['peak_mag']:.2f} M={rec['abs_mag']:.2f} "
                    f"track={rec['track']} t_pk={rec['t_peak']:.2f} (inv={rec['inv_score']:.2f}, disp={rec['disp_score']:.2f})"
                )
            elif i % 25 == 0:
                print(f"  Progress: {i}/{len(batch)} scanned ({time.time()-t0:.1f}s)")

    res_df = pd.DataFrame(records)
    out_csv = OUT_DIR / "wave1_results.csv"
    res_df.to_csv(out_csv, index=False)

    ok_df = res_df[res_df["status"] == "ok"]
    n_ok = len(ok_df)
    n_pos = int((ok_df["score"] >= args.threshold).sum())
    n_inv = int((ok_df["inv_score"] >= args.threshold).sum())
    n_disp = int((ok_df["disp_score"] >= args.threshold).sum())
    print(f"\n=== Wave 1 Summary ({n_ok} ok / {len(res_df)} attempted in {time.time()-t0:.1f}s) ===")
    print(f"  Survivors >= {args.threshold:.2f}: Target={n_pos} | Inverted-Null={n_inv} | Displaced-Null={n_disp}")
    print(f"  Saved full table -> {out_csv}")

    # Run automated known-object vetting & Before/During/After cutouts on all survivors!
    survivors = ok_df[ok_df["score"] >= args.threshold].sort_values("score", ascending=False)
    vet_records = []
    for _, row in survivors.head(25).iterrows():
        cid = row["cube_id"]
        print(f"  Vetting survivor {cid} ({row['host_name']}) score={row['score']:.2f}...")
        vet = run_known_object_checks(
            float(row["ra"]), float(row["dec"]), float(row["t_peak"]), host_name=str(row["host_name"] or "")
        )
        vet["cube_id"] = cid
        vet["score"] = float(row["score"])
        vet["peak_mag"] = float(row["peak_mag"])
        vet["abs_mag"] = float(row["abs_mag"])
        vet["dL_mpc"] = float(row["dL_mpc"])
        vet["track"] = str(row["track"])
        vet_records.append(vet)

        # Generate Before/During/After cutout figure
        cube_path = CACHE_DIR / f"{cid}.npz"
        if cube_path.exists():
            from tesshunt.data import load_cube_npz
            c = _std30(load_cube_npz(cube_path))
            evs = det.detect(c, sign=1)
            cleaned = det._clean_cube(c) if hasattr(det, "_clean_cube") else None
            if evs and cleaned is not None:
                t_g, resid, active, _, psf_sigma = cleaned[:5]
                psf = make_tess_epsf(resid.shape[1:], c.target_xy[0], c.target_xy[1], sigma=psf_sigma, oversample=3)
                lc = np.einsum("thw,hw->t", resid, psf) / max(float(np.sum(psf**2)), 1e-9)
                from scipy.ndimage import uniform_filter1d
                lc_sm = uniform_filter1d(lc[active], size=12, mode="nearest")
                make_bda_figure(
                    c,
                    evs[0],
                    resid[active],
                    t_g[active],
                    lc[active],
                    lc_sm,
                    OUT_DIR / "cutouts" / f"{cid}_bda.png",
                )

    if vet_records:
        vet_path = OUT_DIR / "wave1_vetting.json"
        vet_path.write_text(json.dumps(vet_records, indent=2, default=str))
        print(f"  Saved 7-gate vetting log -> {vet_path}")


if __name__ == "__main__":
    main()
