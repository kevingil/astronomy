#!/usr/bin/env python3
"""High-throughput resumable Wave 4 off-nuclear archival sweep of post-Sector-39 southern
TESS galaxy-sectors (Sectors 61-69, 87-106; Cycle 5-8 200s FFI cadence binned to 30m).

Architecture:
  - Target catalog: runs/wave4/wave4_targets.csv (5,253 post-S39 galaxy-sectors across
    1,100 southern massive galaxies, ranked by M_* / dL^2; supports --max-dl filtering).
  - Detector: frozen v19_offnuclear_glrt (nuclear + off-nuclear r <= 3.5 px / ~73.5").
  - Exact WCS astrometry: saves candidate sky position (ra_cand, dec_cand) and angular
    offset sep_arcsec from host nucleus via tesshunt.data.pixel_to_sky().
  - Pipelined execution: 8-thread MAST downloader overlapped with 4-process GIL-free CPU pool.
  - Matched null controls: +1 target, -1 inverted null, +4 px displaced-sky twin on every cube.
  - Vetting (--vet): queries VizieR (Asiago SN, Fausnaugh+2023, VSX, Gaia DR3), JPL small bodies,
    and ALeRCE at exact (ra_cand, dec_cand) and renders off-nuclear-centered BDA cutouts.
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
from astropy.coordinates import SkyCoord
from astropy.time import Time
import astropy.units as u
from scipy.ndimage import uniform_filter1d

WAVE4_DIR = Path(__file__).resolve().parent
ROOT = WAVE4_DIR.parent / "tess-transients"
sys.path.insert(0, str(ROOT))

from tesshunt.catalogs import (
    _vizier_cone,
    query_alerce_cone,
    query_jpl_small_bodies,
    query_literature_and_skydex,
)
from tesshunt.data import fetch_tesscut_cube, load_cube_npz, pixel_to_sky, save_cube_npz
from tesshunt.detectors.common import bin_cube_to_cadence
from tesshunt.detectors.v19_offnuclear_glrt import OffNuclearVraennGlrtDetectorV19
from tesshunt.models import make_tess_epsf
from tesshunt.vetting import make_bda_figure

CACHE_DIR = WAVE4_DIR / "cache" / "wave4_cubes"
OUT_DIR = WAVE4_DIR / "runs"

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
    _WORKER_DET = OffNuclearVraennGlrtDetectorV19()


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
    npz_path = CACHE_DIR / f"{cid}.npz"
    try:
        if npz_path.exists():
            # Verify not corrupted partial file
            try:
                _ = load_cube_npz(npz_path)
                return {**item, "dl_status": "ok", "npz_path": str(npz_path)}
            except Exception:
                npz_path.unlink(missing_ok=True)
        # Fetch in memory (skip 9x larger raw 200s zlib compression), bin to 30m, then save compact 30m NPZ!
        cube = fetch_tesscut_cube(
            ra=item["ra"],
            dec=item["dec"],
            sector=item["sector"],
            cube_id=cid,
            size=17,
            cache_dir=None,
            meta={
                "glade_id": item["glade_id"],
                "host_name": item["host_name"],
                "dL_mpc": item["dL_mpc"],
                "mstar_1e10": item["mstar_1e10"],
            },
        )
        if cube is None:
            return {**item, "dl_status": "no_cutout"}
        cube30 = _std30(cube)
        save_cube_npz(cube30, npz_path)
        return {**item, "dl_status": "ok", "npz_path": str(npz_path)}
    except Exception as exc:
        npz_path.unlink(missing_ok=True)
        return {**item, "dl_status": "fetch_error", "error": str(exc)[:140]}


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
        # Exact off-nuclear candidate sky coordinates via saved TESSCut WCS
        if ev_pos is not None:
            cx_c = float(cube.target_xy[0]) + float(ev_pos.centroid_dx)
            cy_c = float(cube.target_xy[1]) + float(ev_pos.centroid_dy)
            ra_c, dec_c = pixel_to_sky(cube, cx_c, cy_c)
            sep_arcsec = float(
                SkyCoord(item["ra"] * u.deg, item["dec"] * u.deg).separation(SkyCoord(ra_c * u.deg, dec_c * u.deg)).arcsec
            )
            r_off_px = float(np.hypot(ev_pos.centroid_dx, ev_pos.centroid_dy))
        else:
            ra_c, dec_c, sep_arcsec, r_off_px = item["ra"], item["dec"], 0.0, 0.0

        # Prune quiet cutouts from disk to save space (200s cubes are ~15 MB each!)
        if pos_score < 5.5 and inv_score < 5.5:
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
            "ra_cand": ra_c,
            "dec_cand": dec_c,
            "sep_arcsec": round(sep_arcsec, 1),
            "r_off_px": round(r_off_px, 2),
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
        try:
            npz_path.unlink(missing_ok=True)
        except Exception:
            pass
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
    print(f"\n=== Wave 4 Post-S39 Off-Nuclear Summary ({len(ok_df)} ok / {len(res_df)} total) ===", flush=True)
    for th in (threshold, threshold + 1.5, 10.0, 12.0):
        print(
            f"  Threshold >= {th:5.2f}: Target={(ok_df.score>=th).sum():3d} | "
            f"InvNull={(ok_df.inv_score>=th).sum():3d} | DispNull={(ok_df.disp_score>=th).sum():3d}",
            flush=True,
        )

    # Combine all waves for cross-sector recurrence lookup
    frames = [ok_df]
    for prev_w in (1, 2, 3):
        p = ROOT / "runs" / f"wave{prev_w}" / f"wave{prev_w}_results.csv"
        if p.exists():
            d = pd.read_csv(p)
            frames.append(d[d["status"] == "ok"])
    all_ok = pd.concat(frames, ignore_index=True)

    surv = ok_df[ok_df["score"] >= threshold].sort_values("score", ascending=False).reset_index(drop=True)
    print(f"\nVetting ALL {len(surv)} Wave 4 survivors (score >= {threshold:.2f}) at exact candidate WCS...", flush=True)
    det = OffNuclearVraennGlrtDetectorV19()
    vet_records = []

    for idx_s, (_, row) in enumerate(surv.iterrows(), 1):
        cid = str(row["cube_id"])
        gid = str(row["glade_id"])
        hname = str(row["host_name"]) if pd.notna(row["host_name"]) else ""
        ra_c = float(row["ra_cand"]) if pd.notna(row.get("ra_cand")) else float(row["ra"])
        dec_c = float(row["dec_cand"]) if pd.notna(row.get("dec_cand")) else float(row["dec"])
        tp = float(row["t_peak"])
        iso = Time(tp + 2457000.0, format="jd", scale="tdb").utc.iso
        same_g = all_ok[all_ok["glade_id"].astype(str) == gid].sort_values("sector")
        sec_sum = [(int(x.sector), round(float(x.score), 2), round(float(x.inv_score), 2)) for _, x in same_g.iterrows()]

        # Sequential VizieR queries (zero rate-limit timeouts!) centered at EXACT candidate sky pos
        checks = {
            "asiago_sn": _vizier_cone("B/sn/sncat", ra_c, dec_c, radius_arcsec=45.0),
            "fausnaugh23_tess_sn": _vizier_cone("J/ApJ/956/108", ra_c, dec_c, radius_arcsec=45.0),
            "vsx_variables": _vizier_cone("B/vsx/vsx", ra_c, dec_c, radius_arcsec=45.0),
            "gaia_dr3_nearby": _vizier_cone("I/355/gaiadr3", ra_c, dec_c, radius_arcsec=25.0),
            "jpl_small_bodies": query_jpl_small_bodies(ra_c, dec_c, tp),
            "alerce_ztf": query_alerce_cone(ra_c, dec_c, radius_arcsec=25.0),
            "lit_skydex": query_literature_and_skydex(hname if hname not in ("", "-", "nan") else "", ra_c, dec_c),
        }
        time.sleep(0.25)

        cp = CACHE_DIR / f"{cid}.npz"
        if not cp.exists():
            fetch_tesscut_cube(ra=float(row["ra"]), dec=float(row["dec"]), sector=int(row["sector"]), cube_id=cid, size=17, cache_dir=CACHE_DIR)
        if cp.exists():
            c = _std30(load_cube_npz(cp))
            evs = det.detect(c, sign=1)
            cleaned = det._clean_cube(c)
            if evs and cleaned is not None:
                t_g, resid, active, _, psf_s = cleaned[:5]
                ox, oy = evs[0].diagnostics.get("subxy", (0.0, 0.0))
                psf = make_tess_epsf(resid.shape[1:], c.target_xy[0] + float(ox), c.target_xy[1] + float(oy), sigma=psf_s, oversample=3)
                lc = np.einsum("thw,hw->t", resid, psf) / max(float(np.sum(psf**2)), 1e-9)
                lc_sm = uniform_filter1d(lc[active], size=12, mode="nearest")
                make_bda_figure(c, evs[0], resid[active], t_g[active], lc[active], lc_sm, OUT_DIR / "cutouts" / f"{cid}_bda.png")

        rec = {
            "cube_id": cid,
            "glade_id": gid,
            "host_name": hname,
            "ra_host": float(row["ra"]),
            "dec_host": float(row["dec"]),
            "ra_cand": ra_c,
            "dec_cand": dec_c,
            "sep_arcsec": float(row.get("sep_arcsec", 0.0)),
            "r_off_px": float(row.get("r_off_px", 0.0)),
            "sector": int(row["sector"]),
            "dL_mpc": float(row["dL_mpc"]),
            "score": float(row["score"]),
            "inv_score": float(row["inv_score"]),
            "disp_score": float(row["disp_score"]),
            "peak_mag": float(row["peak_mag"]),
            "abs_mag": float(row["abs_mag"]),
            "t_peak_btjd": tp,
            "t_peak_utc": iso,
            "track": str(row["track"]),
            "diagnostics": json.loads(row["diagnostics"]),
            "all_sectors": sec_sum,
            "checks": checks,
        }
        vet_records.append(rec)

        n_vsx = checks["vsx_variables"].get("count", 0) or 0
        n_f23 = checks["fausnaugh23_tess_sn"].get("count", 0) or 0
        n_as = checks["asiago_sn"].get("count", 0) or 0
        flags = []
        if n_f23: flags.append("FAUSNAUGH")
        if n_as: flags.append(f"ASIAGO:{[x.get('SN') for x in checks['asiago_sn'].get('rows',[])[:2]]}")
        if n_vsx: flags.append(f"VSX:{[(x.get('Name'),x.get('Type')) for x in checks['vsx_variables'].get('rows',[])[:2]]}")
        if sum(1 for _, sc, _ in sec_sum if sc >= threshold) >= 2: flags.append("RECUR")
        if rec["inv_score"] >= 0.5 * rec["score"]: flags.append(f"HI_INV({rec['inv_score']:.1f})")
        fstr = " | ".join(flags) if flags else "*** CLEAN UNCATALOGED ***"
        print(
            f"{idx_s:2d}. {cid:18s} {hname:11s} dL={rec['dL_mpc']:4.1f} sep={rec['sep_arcsec']:4.1f}\" "
            f"sc={rec['score']:5.2f} inv={rec['inv_score']:5.2f} {rec['track']:7s} T={rec['peak_mag']:5.2f} "
            f"M={rec['abs_mag']:6.2f} ({iso[:10]}) -> {fstr}",
            flush=True,
        )

    (OUT_DIR / "wave4_vetting.json").write_text(json.dumps(vet_records, indent=2, default=str))
    print(f"\nSaved {len(vet_records)} Wave 4 vetting records -> {OUT_DIR / 'wave4_vetting.json'}", flush=True)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--offset", type=int, default=0)
    ap.add_argument("--limit", type=int, default=200)
    ap.add_argument("--max-dl", type=float, default=100.0, help="Optional distance filter (Mpc)")
    ap.add_argument("--threshold", type=float, default=7.50)
    ap.add_argument("--dl-workers", type=int, default=8)
    ap.add_argument("--cpu-workers", type=int, default=4)
    ap.add_argument("--chunk-size", type=int, default=25)
    ap.add_argument("--vet", action="store_true")
    args = ap.parse_args()

    OUT_DIR.mkdir(parents=True, exist_ok=True)
    CACHE_DIR.mkdir(parents=True, exist_ok=True)
    targets_csv = OUT_DIR / "wave4_targets.csv"
    out_csv = OUT_DIR / "wave4_results.csv"

    if args.vet:
        run_vetting(out_csv, args.threshold)
        return

    df_all = pd.read_csv(targets_csv)
    if args.max_dl < 100.0:
        df_all = df_all[df_all["dL_num"] <= args.max_dl].reset_index(drop=True)
    sub = df_all.iloc[args.offset : args.offset + args.limit].copy()

    done_ids: set[str] = set()
    rows_out: list[dict] = []
    if out_csv.exists():
        prev = pd.read_csv(out_csv)
        rows_out = prev.to_dict("records")
        done_ids = set(prev["cube_id"].astype(str))

    todo = []
    for _, r in sub.iterrows():
        cid = f"W4_G{int(r['GLADE+'])}_S{int(r['sector']):03d}"
        if cid in done_ids:
            continue
        todo.append(
            {
                "cube_id": cid,
                "glade_id": str(int(r["GLADE+"])),
                "host_name": str(r.get("HyperLEDA", "")) if pd.notna(r.get("HyperLEDA")) else "",
                "ra": float(r["RAJ2000"]),
                "dec": float(r["DEJ2000"]),
                "sector": int(r["sector"]),
                "dL_mpc": float(r["dL_num"]),
                "mstar_1e10": float(r["Mstar_num"]),
            }
        )

    print(
        f"Wave 4 (v19 off-nuclear post-S39): offset={args.offset}, limit={args.limit}, max_dl={args.max_dl}, "
        f"todo={len(todo)}, already_done={len(done_ids)}, dl={args.dl_workers}, cpu={args.cpu_workers}",
        flush=True,
    )
    if not todo:
        return

    t_start = time.time()
    n_done = 0
    chunks = [todo[i : i + args.chunk_size] for i in range(0, len(todo), args.chunk_size)]

    with (
        concurrent.futures.ThreadPoolExecutor(max_workers=args.dl_workers) as dl_ex,
        concurrent.futures.ProcessPoolExecutor(max_workers=args.cpu_workers, initializer=_init_worker) as cpu_ex,
    ):
        dl_futs = [dl_ex.submit(_download_one, x) for x in chunks[0]]
        for ci, chunk in enumerate(chunks):
            dl_items = [f.result() for f in dl_futs]
            if ci + 1 < len(chunks):
                dl_futs = [dl_ex.submit(_download_one, x) for x in chunks[ci + 1]]

            chunk_res = list(cpu_ex.map(_detect_one, dl_items))
            for res in chunk_res:
                rows_out.append(res)
                n_done += 1
                if res.get("status") == "ok" and float(res.get("score", 0.0)) >= args.threshold:
                    print(
                        f"  *** HIT {res['cube_id']} ({res['host_name']}, dL={res['dL_mpc']:.1f}Mpc, sep={res['sep_arcsec']:.1f}\") "
                        f"score={res['score']:.2f} (inv={res['inv_score']:.2f}, disp={res['disp_score']:.2f}) "
                        f"T={res['peak_mag']:.2f} M={res['abs_mag']:.2f} {res['track']} tp={res['t_peak']:.2f}",
                        flush=True,
                    )

            pd.DataFrame(rows_out).to_csv(out_csv, index=False)
            ok_so_far = [x for x in rows_out if x.get("status") == "ok"]
            n_hits = sum(1 for x in ok_so_far if float(x.get("score", 0.0)) >= args.threshold)
            n_inv = sum(1 for x in ok_so_far if float(x.get("inv_score", 0.0)) >= args.threshold)
            n_disp = sum(1 for x in ok_so_far if float(x.get("disp_score", 0.0)) >= args.threshold)
            rate = n_done / max(time.time() - t_start, 0.1)
            print(
                f"  [chunk {ci+1}/{len(chunks)}] +{n_done}/{len(todo)} (total={len(rows_out)}, {rate:.2f} cubes/s) "
                f"| >={args.threshold:.2f}: T={n_hits} Inv={n_inv} Disp={n_disp}",
                flush=True,
            )

    print(f"Batch complete: {n_done} new cubes in {time.time()-t_start:.1f}s -> {out_csv}", flush=True)


if __name__ == "__main__":
    main()
