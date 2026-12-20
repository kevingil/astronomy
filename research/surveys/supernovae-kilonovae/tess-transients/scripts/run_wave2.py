#!/usr/bin/env python3
"""Pre-registered Wave 2 Southern-Sky Archival Scan (rows offset..offset+limit of wave1_targets.csv).

Key upgrades over Wave 1:
  - Uses v18_compstar_vraenn_glrt (comparison-star thermal focus veto + 9x9 neighbor-bleed veto
    + Villar SpatialVRAENN + IsolationForest).
  - Incremental checkpointing every batch to wave2_results.csv (resumable with zero lost work!).
  - Matched empirical null controls (inverted-flux -1 and displaced-sky +4 px) on EVERY cube.
  - Fast non-hanging catalog vetting (Asiago SN, Fausnaugh+2023, VSX, Gaia DR3, ALeRCE, OpenAlex,
    Skydex llms.txt) + Before/During/After cutout PNGs on all survivors above frozen threshold.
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
from astropy.time import Time
from scipy.ndimage import uniform_filter1d

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from tesshunt.catalogs import (
    _vizier_cone,
    query_alerce_cone,
    query_jpl_small_bodies,
    query_literature_and_skydex,
)
from tesshunt.data import fetch_tesscut_cube, load_cube_npz
from tesshunt.detectors.common import bin_cube_to_cadence
from tesshunt.models import make_tess_epsf
from tesshunt.vetting import make_bda_figure

CACHE_DIR = ROOT / "cache" / "wave2_cubes"
W1_CACHE_DIR = ROOT / "cache" / "wave1_cubes"
W1_OUT_DIR = ROOT / "runs" / "wave1"
OUT_DIR = ROOT / "runs" / "wave2"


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
    p.add_argument("--detector", default="v18_compstar_vraenn_glrt:CompStarVraennGlrtDetectorV18")
    p.add_argument("--threshold", type=float, default=5.88, help="Frozen Lockbox 1% FAR threshold")
    p.add_argument("--offset", type=int, default=200, help="Start row in wave1_targets.csv (after Wave 1's 200)")
    p.add_argument("--limit", type=int, default=500, help="Number of Wave 2 galaxy-sectors to scan")
    p.add_argument("--workers", type=int, default=6)
    p.add_argument("--vet-only", action="store_true", help="Skip scanning and only vet existing wave2_results.csv")
    args = p.parse_args()

    OUT_DIR.mkdir(parents=True, exist_ok=True)
    CACHE_DIR.mkdir(parents=True, exist_ok=True)
    t0 = time.time()

    target_csv = W1_OUT_DIR / "wave1_targets.csv"
    if not target_csv.exists():
        raise FileNotFoundError(f"Missing {target_csv}; run Wave 1 target generation first.")
    targets = pd.read_csv(target_csv)
    batch = targets.iloc[args.offset : args.offset + args.limit].copy().reset_index(drop=True)

    out_csv = OUT_DIR / "wave2_results.csv"
    done_df = pd.read_csv(out_csv) if out_csv.exists() else pd.DataFrame()
    done_ids = set(done_df["cube_id"].astype(str)) if len(done_df) else set()

    det = load_detector(args.detector)

    if not args.vet_only:
        todo_rows = []
        for idx, row in batch.iterrows():
            gid = str(row["GLADE+"]).strip()
            sec = int(row["sector"])
            cid = f"W2_G{gid}_S{sec:02d}"
            if cid not in done_ids:
                todo_rows.append((idx, row))

        print(
            f"Wave 2 scan: {len(todo_rows)} remaining / {len(batch)} target galaxy-sectors "
            f"(offset={args.offset}, detector={args.detector}, threshold={args.threshold:.2f}, workers={args.workers})",
            flush=True,
        )

        def _scan_one(row_tuple):
            _, row = row_tuple
            gid = str(row["GLADE+"]).strip()
            hname = str(row.get("HyperLEDA", "") or "").strip()
            ra = float(row["RAJ2000"])
            dec = float(row["DEJ2000"])
            sec = int(row["sector"])
            dl = float(row["dL"])
            mstar = float(row["Mstar_num"]) if pd.notna(row.get("Mstar_num")) else np.nan
            cid = f"W2_G{gid}_S{sec:02d}"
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
            evs_pos = det.detect(cube, sign=1)
            ev_pos = evs_pos[0] if evs_pos else None

            evs_inv = det.detect(cube, sign=-1)
            inv_score = float(evs_inv[0].score) if evs_inv else 0.0

            H, W = cube.flux.shape[1], cube.flux.shape[2]
            nx = float(np.clip(cube.target_xy[0] + 4.0, 3.0, W - 4.0))
            twin = dataclasses.replace(cube, cube_id=f"DISP_{cid}", target_xy=(nx, cube.target_xy[1]))
            evs_disp = det.detect(twin, sign=1)
            disp_score = float(evs_disp[0].score) if evs_disp else 0.0

            return {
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

        new_records = []
        if todo_rows:
            with concurrent.futures.ThreadPoolExecutor(max_workers=args.workers) as ex:
                for i, rec in enumerate(ex.map(_scan_one, todo_rows), 1):
                    new_records.append(rec)
                    if rec.get("status") == "ok" and rec["score"] >= args.threshold:
                        print(
                            f"  [HIT {len(done_ids)+i}/{len(batch)}] {rec['cube_id']} ({rec['host_name']}) "
                            f"dL={rec['dL_mpc']:.1f}Mpc score={rec['score']:.2f} T={rec['peak_mag']:.2f} "
                            f"M={rec['abs_mag']:.2f} track={rec['track']} t_pk={rec['t_peak']:.2f} "
                            f"(inv={rec['inv_score']:.2f}, disp={rec['disp_score']:.2f})",
                            flush=True,
                        )
                    if i % 25 == 0 or i == len(todo_rows):
                        # Incremental checkpoint to disk!
                        comb = pd.concat([done_df, pd.DataFrame(new_records)], ignore_index=True)
                        comb = comb.drop_duplicates(subset=["cube_id"], keep="last")
                        comb.to_csv(out_csv, index=False)
                        print(
                            f"  Checkpoint: {len(comb)}/{len(batch)} saved ({time.time()-t0:.1f}s)",
                            flush=True,
                        )

    res_df = pd.read_csv(out_csv) if out_csv.exists() else pd.DataFrame()
    ok_df = res_df[res_df["status"] == "ok"].copy()
    print(f"\n=== Wave 2 Summary ({len(ok_df)} ok / {len(res_df)} total in {time.time()-t0:.1f}s) ===", flush=True)
    for th in (args.threshold, 6.50, 8.00, 10.00):
        print(
            f"  Threshold >= {th:5.2f}: Target={(ok_df.score>=th).sum():2d} | "
            f"InvNull={(ok_df.inv_score>=th).sum():2d} | DispNull={(ok_df.disp_score>=th).sum():2d}",
            flush=True,
        )

    # Combine with Wave 1 for cross-wave multi-sector recurrence lookup
    w1_csv = W1_OUT_DIR / "wave1_results.csv"
    all_ok = ok_df.copy()
    if w1_csv.exists():
        w1_df = pd.read_csv(w1_csv)
        w1_ok = w1_df[w1_df["status"] == "ok"]
        all_ok = pd.concat([w1_ok, ok_df], ignore_index=True)

    # Run fast automated vetting + BDA cutouts on all Wave 2 survivors!
    survivors = ok_df[ok_df["score"] >= args.threshold].sort_values("score", ascending=False)
    vet_records = []
    for _, row in survivors.head(30).iterrows():
        cid = str(row["cube_id"])
        gid = str(row["glade_id"])
        hname = str(row["host_name"]) if pd.notna(row["host_name"]) else ""
        ra, dec, tp = float(row["ra"]), float(row["dec"]), float(row["t_peak"])
        iso = Time(tp + 2457000.0, format="jd", scale="tdb").utc.iso
        same_g = all_ok[all_ok["glade_id"].astype(str) == gid].sort_values("sector")
        sec_sum = [(int(x.sector), round(float(x.score), 2), round(float(x.inv_score), 2)) for _, x in same_g.iterrows()]

        print(
            f"\n--- Vetting {cid} ({hname}) dL={row.dL_mpc:.1f}Mpc score={row.score:.2f} "
            f"(inv={row.inv_score:.2f}, disp={row.disp_score:.2f}) T={row.peak_mag:.2f} M={row.abs_mag:.2f} ---",
            flush=True,
        )
        print(f"    t_pk={tp:.2f} ({iso}) track={row.track} sectors={sec_sum}", flush=True)
        print(f"    diag={row.diagnostics}", flush=True)

        checks = {
            "asiago_sn": _vizier_cone("B/sn/sncat", ra, dec, radius_arcsec=60.0),
            "fausnaugh23_tess_sn": _vizier_cone("J/ApJ/956/108", ra, dec, radius_arcsec=60.0),
            "vsx_variables": _vizier_cone("B/vsx/vsx", ra, dec, radius_arcsec=60.0),
            "gaia_dr3_nearby": _vizier_cone("I/355/gaiadr3", ra, dec, radius_arcsec=30.0),
            "jpl_small_bodies": query_jpl_small_bodies(ra, dec, tp),
            "alerce_ztf": query_alerce_cone(ra, dec, radius_arcsec=30.0),
            "lit_skydex": query_literature_and_skydex(hname if hname not in ("", "-", "nan") else "", ra, dec),
        }
        for k, v in checks.items():
            if isinstance(v, dict):
                st = v.get("status", "ok")
                n = v.get("n_matches", v.get("count", len(v.get("rows", [])) if "rows" in v else "?"))
                extra = ""
                if k in ("asiago_sn", "fausnaugh23_tess_sn", "vsx_variables", "jpl_small_bodies") and n not in (0, "?", None):
                    extra = f" -> {str(v.get('rows', v.get('matches', v)))[:220]}"
                print(f"    [{k:20s}] status={st} n={n}{extra}", flush=True)

        cp = CACHE_DIR / f"{cid}.npz"
        if cp.exists():
            c = _std30(load_cube_npz(cp))
            evs = det.detect(c, sign=1)
            cleaned = det._clean_cube(c)
            if evs and cleaned is not None:
                t_g, resid, active, _, psf_s = cleaned[:5]
                psf = make_tess_epsf(resid.shape[1:], c.target_xy[0], c.target_xy[1], sigma=psf_s, oversample=3)
                lc = np.einsum("thw,hw->t", resid, psf) / max(float(np.sum(psf**2)), 1e-9)
                lc_sm = uniform_filter1d(lc[active], size=12, mode="nearest")
                png_path = OUT_DIR / "cutouts" / f"{cid}_bda.png"
                make_bda_figure(c, evs[0], resid[active], t_g[active], lc[active], lc_sm, png_path)
                print(f"    Saved BDA cutout -> {png_path}", flush=True)

        vet_records.append(
            {
                "cube_id": cid,
                "glade_id": gid,
                "host_name": hname,
                "ra": ra,
                "dec": dec,
                "dL_mpc": float(row.dL_mpc),
                "score": float(row.score),
                "inv_score": float(row.inv_score),
                "disp_score": float(row.disp_score),
                "peak_mag": float(row.peak_mag),
                "abs_mag": float(row.abs_mag),
                "t_peak_btjd": tp,
                "t_peak_utc": iso,
                "track": str(row.track),
                "diagnostics": json.loads(row.diagnostics),
                "all_sectors": sec_sum,
                "checks": checks,
            }
        )

    vet_path = OUT_DIR / "wave2_vetting.json"
    vet_path.write_text(json.dumps(vet_records, indent=2, default=str))
    print(f"\nSaved Wave 2 vetting JSON ({len(vet_records)} survivors) -> {vet_path}", flush=True)


if __name__ == "__main__":
    main()
