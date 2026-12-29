#!/usr/bin/env python3
"""High-throughput resumable Wave 3 archival sweep of ALL remaining pre-ATLAS-South southern
galaxy-sectors (rows 500..4225 of runs/wave1/wave1_targets.csv = 3,726 galaxy-sectors).

Architecture:
  - I/O stage: 12-thread concurrent MAST Tesscut downloader in 50-cube chunks.
  - Compute stage: 4-process ProcessPoolExecutor running frozen v18_compstar_vraenn_glrt
    (+1 target, -1 inverted null, +4 px displaced-sky twin) with zero Python GIL contention.
  - Disk hygiene: keeps cached .npz cutouts for every cube with score >= 4.5 or inv >= 4.5
    and prunes quiet <4.5 .npz files after checkpointing to wave3_results.csv.
  - Vetting mode (--vet): runs full open-API vetting (Asiago SN, Fausnaugh+2023, VSX, Gaia DR3,
    JPL small bodies, ALeRCE, OpenAlex, Skydex) + Before/During/After cutouts on all survivors.
"""

from __future__ import annotations

import os

os.environ.setdefault("OMP_NUM_THREADS", "1")
os.environ.setdefault("OPENBLAS_NUM_THREADS", "1")
os.environ.setdefault("MKL_NUM_THREADS", "1")
os.environ.setdefault("NUMEXPR_NUM_THREADS", "1")

import argparse
import concurrent.futures
import dataclasses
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
from tesshunt.detectors.v18_compstar_vraenn_glrt import CompStarVraennGlrtDetectorV18
from tesshunt.models import make_tess_epsf
from tesshunt.vetting import make_bda_figure

CACHE_DIR = ROOT / "cache" / "wave3_cubes"
W1_OUT_DIR = ROOT / "runs" / "wave1"
W2_OUT_DIR = ROOT / "runs" / "wave2"
OUT_DIR = ROOT / "runs" / "wave3"

# Worker-local singleton detector (initialized once per process!)
_WORKER_DET = None


def _init_worker():
    global _WORKER_DET
    os.environ["OMP_NUM_THREADS"] = "1"
    os.environ["OPENBLAS_NUM_THREADS"] = "1"
    os.environ["MKL_NUM_THREADS"] = "1"
    try:
        import torch
        torch.set_num_threads(1)
    except Exception:
        pass
    _WORKER_DET = CompStarVraennGlrtDetectorV18()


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


def _download_one(item: dict) -> dict:
    cid = item["cube_id"]
    try:
        cube = fetch_tesscut_cube(
            ra=item["ra"],
            dec=item["dec"],
            sector=item["sector"],
            cube_id=cid,
            size=17,
            cache_dir=CACHE_DIR,
            meta={
                "glade_id": item["glade_id"],
                "host_name": item["host_name"],
                "dL_mpc": item["dL_mpc"],
                "mstar_1e10": item["mstar_1e10"],
            },
        )
        if cube is None:
            return {**item, "dl_status": "no_cutout"}
        return {**item, "dl_status": "ok", "npz_path": str(CACHE_DIR / f"{cid}.npz")}
    except Exception as exc:
        return {**item, "dl_status": "fetch_error", "error": str(exc)[:120]}


def _detect_one(item: dict) -> dict:
    if item["dl_status"] != "ok":
        return {
            "cube_id": item["cube_id"],
            "status": item["dl_status"],
            "glade_id": item["glade_id"],
            "host_name": item["host_name"],
            "ra": item["ra"],
            "dec": item["dec"],
            "sector": item["sector"],
            "dL_mpc": item["dL_mpc"],
            "error": item.get("error", ""),
        }
    npz_path = Path(item["npz_path"])
    try:
        cube = _std30(load_cube_npz(npz_path))
        evs_pos = _WORKER_DET.detect(cube, sign=1)
        ev_pos = evs_pos[0] if evs_pos else None

        evs_inv = _WORKER_DET.detect(cube, sign=-1)
        inv_score = float(evs_inv[0].score) if evs_inv else 0.0

        H, W = cube.flux.shape[1], cube.flux.shape[2]
        nx = float(np.clip(cube.target_xy[0] + 4.0, 3.0, W - 4.0))
        twin = dataclasses.replace(cube, cube_id=f"DISP_{item['cube_id']}", target_xy=(nx, cube.target_xy[1]))
        evs_disp = _WORKER_DET.detect(twin, sign=1)
        disp_score = float(evs_disp[0].score) if evs_disp else 0.0

        pos_score = float(ev_pos.score) if ev_pos else 0.0
        # Prune quiet cutouts from disk to keep cache lean; keep all interesting cubes >= 4.5!
        if pos_score < 4.5 and inv_score < 4.5 and disp_score < 4.5:
            try:
                npz_path.unlink(missing_ok=True)
            except Exception:
                pass

        dl = item["dL_mpc"]
        return {
            "cube_id": item["cube_id"],
            "status": "ok",
            "glade_id": item["glade_id"],
            "host_name": item["host_name"],
            "ra": item["ra"],
            "dec": item["dec"],
            "sector": item["sector"],
            "dL_mpc": dl,
            "mstar_1e10": item["mstar_1e10"],
            "score": pos_score,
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
    except Exception as exc:
        return {
            "cube_id": item["cube_id"],
            "status": "detect_error",
            "glade_id": item["glade_id"],
            "host_name": item["host_name"],
            "ra": item["ra"],
            "dec": item["dec"],
            "sector": item["sector"],
            "dL_mpc": item["dL_mpc"],
            "error": str(exc)[:160],
        }


def run_vetting(out_csv: Path, threshold: float):
    res_df = pd.read_csv(out_csv)
    ok_df = res_df[res_df["status"] == "ok"].copy()
    print(f"\n=== Wave 3 Full Summary ({len(ok_df)} ok / {len(res_df)} total) ===", flush=True)
    for th in (threshold, 6.50, 8.00, 10.00):
        print(
            f"  Threshold >= {th:5.2f}: Target={(ok_df.score>=th).sum():3d} | "
            f"InvNull={(ok_df.inv_score>=th).sum():3d} | DispNull={(ok_df.disp_score>=th).sum():3d}",
            flush=True,
        )

    # Combine Waves 1, 2, 3 for complete cross-wave multi-sector recurrence lookup!
    frames = [ok_df]
    for prev_csv in (W1_OUT_DIR / "wave1_results.csv", W2_OUT_DIR / "wave2_results.csv"):
        if prev_csv.exists():
            d = pd.read_csv(prev_csv)
            frames.append(d[d["status"] == "ok"])
    all_ok = pd.concat(frames, ignore_index=True)

    surv = ok_df[ok_df["score"] >= threshold].sort_values("score", ascending=False)
    print(f"\nVetting ALL {len(surv)} Wave 3 survivors (score >= {threshold:.2f})...", flush=True)
    det = CompStarVraennGlrtDetectorV18()
    vet_records = []

    for idx_s, (_, row) in enumerate(surv.iterrows(), 1):
        cid = str(row["cube_id"])
        gid = str(row["glade_id"])
        hname = str(row["host_name"]) if pd.notna(row["host_name"]) else ""
        ra, dec, tp = float(row["ra"]), float(row["dec"]), float(row["t_peak"])
        iso = Time(tp + 2457000.0, format="jd", scale="tdb").utc.iso
        same_g = all_ok[all_ok["glade_id"].astype(str) == gid].sort_values("sector")
        sec_sum = [(int(x.sector), round(float(x.score), 2), round(float(x.inv_score), 2)) for _, x in same_g.iterrows()]

        print(
            f"\n[{idx_s}/{len(surv)}] {cid} ({hname}) dL={row.dL_mpc:.1f}Mpc score={row.score:.2f} "
            f"(inv={row.inv_score:.2f}, disp={row.disp_score:.2f}) T={row.peak_mag:.2f} M={row.abs_mag:.2f}",
            flush=True,
        )
        print(f"    RA={ra:.5f} Dec={dec:.5f} t_pk={tp:.2f} ({iso}) track={row.track} sectors={sec_sum}", flush=True)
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

        # Ensure cutout is present (re-fetch if needed) and render BDA PNG
        cp = CACHE_DIR / f"{cid}.npz"
        if not cp.exists():
            fetch_tesscut_cube(ra=ra, dec=dec, sector=int(row["sector"]), cube_id=cid, size=17, cache_dir=CACHE_DIR)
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
                "sector": int(row["sector"]),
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

    vet_path = OUT_DIR / "wave3_vetting.json"
    vet_path.write_text(json.dumps(vet_records, indent=2, default=str))
    print(f"\nSaved Wave 3 vetting JSON ({len(vet_records)} survivors) -> {vet_path}", flush=True)


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--offset", type=int, default=500)
    p.add_argument("--limit", type=int, default=500)
    p.add_argument("--threshold", type=float, default=5.95)
    p.add_argument("--dl-threads", type=int, default=10)
    p.add_argument("--cpu-procs", type=int, default=4)
    p.add_argument("--chunk-size", type=int, default=50)
    p.add_argument("--vet", action="store_true", help="Run full vetting + BDA cutouts on all Wave 3 survivors")
    args = p.parse_args()

    OUT_DIR.mkdir(parents=True, exist_ok=True)
    CACHE_DIR.mkdir(parents=True, exist_ok=True)
    out_csv = OUT_DIR / "wave3_results.csv"

    if args.vet:
        run_vetting(out_csv, args.threshold)
        return

    t0 = time.time()
    targets = pd.read_csv(W1_OUT_DIR / "wave1_targets.csv")
    batch = targets.iloc[args.offset : args.offset + args.limit].copy().reset_index(drop=True)

    done_df = pd.read_csv(out_csv) if out_csv.exists() else pd.DataFrame()
    done_ids = set(done_df["cube_id"].astype(str)) if len(done_df) else set()

    todo = []
    for _, row in batch.iterrows():
        gid = str(row["GLADE+"]).strip()
        sec = int(row["sector"])
        cid = f"W3_G{gid}_S{sec:02d}"
        if cid in done_ids:
            continue
        todo.append(
            {
                "cube_id": cid,
                "glade_id": gid,
                "host_name": str(row.get("HyperLEDA", "") or "").strip(),
                "ra": float(row["RAJ2000"]),
                "dec": float(row["DEJ2000"]),
                "sector": sec,
                "dL_mpc": float(row["dL"]),
                "mstar_1e10": float(row["Mstar_num"]) if pd.notna(row.get("Mstar_num")) else np.nan,
            }
        )

    print(
        f"Wave 3 batch [{args.offset}..{args.offset+len(batch)-1}]: {len(todo)} remaining / {len(batch)} "
        f"(dl_threads={args.dl_threads}, cpu_procs={args.cpu_procs}, threshold={args.threshold:.2f})",
        flush=True,
    )
    if not todo:
        print("Batch already 100% completed!", flush=True)
        return

    all_new = []
    chunks = [todo[i : i + args.chunk_size] for i in range(0, len(todo), args.chunk_size)]
    with (
        concurrent.futures.ThreadPoolExecutor(max_workers=args.dl_threads) as dl_ex,
        concurrent.futures.ProcessPoolExecutor(max_workers=args.cpu_procs, initializer=_init_worker) as cpu_ex,
    ):
        # Prefetch first chunk immediately
        next_dl_futs = [dl_ex.submit(_download_one, item) for item in chunks[0]]
        done_count = 0
        for ci, chunk in enumerate(chunks):
            tc0 = time.time()
            dl_items = [f.result() for f in next_dl_futs]
            # Immediately start downloading chunk ci+1 while CPU processes chunk ci!
            if ci + 1 < len(chunks):
                next_dl_futs = [dl_ex.submit(_download_one, item) for item in chunks[ci + 1]]
            recs = list(cpu_ex.map(_detect_one, dl_items))
            all_new.extend(recs)
            done_count += len(recs)

            for rec in recs:
                if rec.get("status") == "ok" and rec["score"] >= args.threshold:
                    print(
                        f"  [HIT] {rec['cube_id']} ({rec['host_name']}) dL={rec['dL_mpc']:.1f}Mpc "
                        f"score={rec['score']:.2f} T={rec['peak_mag']:.2f} M={rec['abs_mag']:.2f} "
                        f"track={rec['track']} t_pk={rec['t_peak']:.2f} "
                        f"(inv={rec['inv_score']:.2f}, disp={rec['disp_score']:.2f})",
                        flush=True,
                    )

            comb = pd.concat([done_df, pd.DataFrame(all_new)], ignore_index=True)
            comb = comb.drop_duplicates(subset=["cube_id"], keep="last")
            comb.to_csv(out_csv, index=False)
            n_ok_chunk = sum(1 for r in recs if r.get("status") == "ok")
            print(
                f"  Chunk {done_count}/{len(todo)} ({n_ok_chunk}/{len(chunk)} ok in {time.time()-tc0:.1f}s) "
                f"| total wave3 saved={len(comb)} ({time.time()-t0:.1f}s)",
                flush=True,
            )

    res_df = pd.read_csv(out_csv)
    ok_df = res_df[res_df["status"] == "ok"]
    print(
        f"Batch complete! Wave 3 cumulative: {len(ok_df)} ok / {len(res_df)} total | "
        f"Target>={args.threshold:.2f}: {(ok_df.score>=args.threshold).sum()} | "
        f"InvNull: {(ok_df.inv_score>=args.threshold).sum()} | DispNull: {(ok_df.disp_score>=args.threshold).sum()}",
        flush=True,
    )


if __name__ == "__main__":
    main()
