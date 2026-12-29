#!/usr/bin/env python3
"""Checkpointed, resumable TESS Cycles 5-8 (Sectors 56-90) Blind Galaxy Transient Discovery Sweep.

Uses frozen v5.0 shift-invariant [P, gx, gy] deshifting + quiet-CPM + AstroLoop1D (large, hybrid)
(plus optional AstroLoopCube 3D off-nuclear scoring) with strict empirical null controls
(inverted-flux -1 and +4 px displaced-sky twin) and automated BDA + multi-catalog vetting!

Example:
  .venv/bin/python scripts/run_cycles5to8_sweep.py --n-targets 500 --workers 6 --thresh 5.5
"""

from __future__ import annotations

import argparse
import concurrent.futures
import csv
import dataclasses
import gc
import json
import sys
import time
import warnings
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
from astropy.coordinates import SkyCoord
import astropy.units as u
from astroquery.vizier import Vizier
from tess_stars2px import tess_stars2px_function_entry

warnings.filterwarnings("ignore")

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from snkn.config import CubeFeatureConfig, SequenceFeatureConfig
from snkn.data.cube import CutoutCube, save_cube_npz, standardize_cube_30m
from snkn.data.features import (
    extract_full_sector_sequence,
    extract_spatiotemporal_cube,
    prepare_difference_cube,
)
from snkn.data.tess_ingest import fetch_tesscut_cube, query_glade_allsky, save_feature_shard
from snkn.detect import AstroLoop1DDetector, AstroLoopCubeDetector
from snkn.memory import check_memory_guard, format_memory_status
from snkn.train import load_checkpoint


def deduplicate_spatial_targets(df: pd.DataFrame, sep_arcsec: float = 15.0) -> pd.DataFrame:
    """Remove duplicate GLADE+ entries falling within sep_arcsec in the same TESS sector (keep highest priority)."""
    if len(df) <= 1:
        return df
    keep_mask = np.ones(len(df), dtype=bool)
    sep_deg = sep_arcsec / 3600.0
    for sec, grp in df.groupby("sector", sort=False):
        idxs = grp.index.to_numpy()
        if len(idxs) <= 1:
            continue
        ras = grp["RAJ2000"].to_numpy(dtype=np.float64)
        decs = grp["DEJ2000"].to_numpy(dtype=np.float64)
        cos_d = np.cos(np.radians(decs))
        accepted: list[int] = []
        for k in range(len(idxs)):
            dup = False
            for j in accepted:
                d_dec = abs(decs[k] - decs[j])
                if d_dec < sep_deg:
                    d_ra = abs(((ras[k] - ras[j] + 180.0) % 360.0) - 180.0) * cos_d[k]
                    if np.hypot(d_ra, d_dec) < sep_deg:
                        dup = True
                        break
            if dup:
                keep_mask[idxs[k]] = False
            else:
                accepted.append(k)
    n_drop = int(np.sum(~keep_mask))
    if n_drop > 0:
        print(f"  Spatial deduplication (<{sep_arcsec:.0f}\" per sector): removed {n_drop} duplicate GLADE+ rows.", flush=True)
    return df[keep_mask].reset_index(drop=True)


def build_cycles5to8_target_list(
    out_csv: Path,
    d_min_mpc: float = 10.0,
    d_max_mpc: float = 100.0,
    min_sector: int = 56,
    max_sector: int = 90,
    max_rows: int = 5000,
) -> pd.DataFrame:
    """Pre-register nearby massive GLADE+ galaxies observed in TESS Cycles 5-8 (Sectors 56-90)."""
    if out_csv.exists():
        return pd.read_csv(out_csv)

    print(f"Querying GLADE+ nearby massive galaxies ({d_min_mpc}-{d_max_mpc} Mpc, K<13.5, |b|>=15)...", flush=True)
    df = query_glade_allsky(d_min_mpc=d_min_mpc, d_max_mpc=d_max_mpc, min_abs_b=15.0, max_galaxies=15000)
    df = df[df["Kmag"] <= 13.5].copy().reset_index(drop=True)
    print(f"  Retrieved {len(df)} nearby massive GLADE+ galaxies; mapping to Cycles 5-8 via tess-point...", flush=True)

    ids = np.arange(len(df), dtype=np.int64)
    outID, _, _, outSec, outCam, outCcd, outCol, outRow, _ = tess_stars2px_function_entry(
        ids, df["RAJ2000"].to_numpy(dtype=np.float64), df["DEJ2000"].to_numpy(dtype=np.float64)
    )
    ok = (
        (outSec >= min_sector)
        & (outSec <= max_sector)
        & (outCol >= 65)
        & (outCol <= 2070)
        & (outRow >= 20)
        & (outRow <= 2028)
    )
    hits = df.iloc[outID[ok]].copy().reset_index(drop=True)
    hits["sector"] = outSec[ok]
    hits["camera"] = outCam[ok]
    hits["ccd"] = outCcd[ok]

    # Rank by astrophysical KN/SN discovery rate proxy: L_K / dL^2 (brightest nearby massive hosts first!)
    kmag = pd.to_numeric(hits["Kmag"], errors="coerce").fillna(13.5)
    dl = pd.to_numeric(hits["dL"], errors="coerce").fillna(80.0).clip(lower=10.0)
    # Apparent K-band flux proxy scales with M* / dL^2 directly!
    hits["priority"] = 10.0 ** (-0.4 * (kmag - 10.0)) / np.sqrt(dl / 40.0)
    hits = hits.sort_values("priority", ascending=False).drop_duplicates(subset=["GLADE+", "sector"])
    hits = hits.head(max_rows).reset_index(drop=True)
    hits["cube_id"] = [f"C58_G{int(r['GLADE+'])}_S{int(r['sector']):02d}" for _, r in hits.iterrows()]

    out_csv.parent.mkdir(parents=True, exist_ok=True)
    hits.to_csv(out_csv, index=False)
    print(f"  Frozen Cycles 5-8 target catalog: {len(hits)} galaxy-sectors across S{hits['sector'].min()}-S{hits['sector'].max()} -> {out_csv}", flush=True)
    return hits


def vet_survivor(cube: CutoutCube, row: dict[str, Any], vizier: Vizier) -> dict[str, Any]:
    """Run automated BDA monopole-vs-dipole + comparison-star + VizieR catalog vetting."""
    clean = prepare_difference_cube(cube, sign=1, apply_v5_cpm=True)
    if clean is None:
        return {"disposition": "REJECTED_BAD_CUBE"}
    t = clean.t
    tp = float(row["t_peak"])
    cx, cy = float(row["x_px"]), float(row["y_px"])
    near_edge = bool((tp - t[0] < 1.5) or (t[-1] - tp < 1.5))

    # Internal orbit/downlink-gap thermal-settling guard (catches 7-day Cycles 5-8 0.20-0.25d gaps & Orbit-1 steps!)
    dt_gaps = np.diff(t)
    gap_idx = np.where(dt_gaps >= 0.18)[0]
    min_gap_dist = float("inf")
    for gi in gap_idx:
        # Check distance after gap resumption (settling happens right after a downlink gap)
        d_post = tp - float(t[gi + 1])
        if -0.3 <= d_post <= 1.2:
            min_gap_dist = min(min_gap_dist, abs(d_post))
    near_orbit_gap = bool(min_gap_dist <= 1.0)

    # Post-Earthshine wave check (catches NGC 4319 S74 +342 e-/s scattered-light rebounds!)
    sky_p10 = float(np.percentile(clean.sky_abs, 10))
    sky_exc = np.maximum(clean.sky_abs - sky_p10, 0.0)
    win_sky = (t >= tp - 2.5) & (t <= tp + 1.5)
    local_sky_exc = float(np.max(sky_exc[win_sky])) if np.any(win_sky) else 0.0
    post_earthshine = bool(local_sky_exc >= 150.0)

    m_dur = np.abs(t - tp) <= max(1.2, 0.5 * float(row["duration_days"]))
    m_bg = (t < tp - 3.0) | (t > tp + 5.0)
    if np.sum(m_dur) < 3 or np.sum(m_bg) < 10:
        return {"disposition": "REJECTED_INSUFFICIENT_BDA", "near_edge": near_edge}

    img_dur = np.median(clean.diff[m_dur], axis=0) - np.median(clean.diff[m_bg], axis=0)
    iy_c = int(np.clip(round(cy), 2, 14))
    ix_c = int(np.clip(round(cx), 2, 14))
    patch5 = img_dur[iy_c - 2 : iy_c + 3, ix_c - 2 : ix_c + 3]
    pk_pos = float(np.max(patch5))
    pk_neg = float(np.min(patch5))
    bg_mad = float(np.median(np.abs(img_dur - np.median(img_dur)))) * 1.4826 + 1e-3
    img_snr = pk_pos / bg_mad
    # Monopole purity: reject symmetric dipoles where negative lobe >= 55% of positive peak!
    dipole_ratio = abs(pk_neg) / max(pk_pos, 1e-3)

    # Check raw comparison-star fractional flux change during event (thermal focus check)
    raw_img = np.median(clean.raw_diff[m_dur], axis=0) - np.median(clean.raw_diff[m_bg], axis=0)
    st = clean.static_img
    yy, xx = np.mgrid[0:17, 0:17]
    comp_m = (np.hypot(xx - 8, yy - 8) >= 4.0) & (st > 200.0)
    comp_df = float(np.median(np.abs(raw_img[comp_m]) / np.maximum(st[comp_m], 1.0))) if np.any(comp_m) else 0.0
    host_df = float(pk_pos / max(st[iy_c, ix_c], 20.0))

    # Multi-catalog VizieR cross-match within 60 arcsec
    sc = SkyCoord(float(row["ra"]), float(row["dec"]), unit="deg")
    matches = []
    for cname, cid in [("VSX", "B/vsx/vsx"), ("AsiagoSN", "B/sn/sncat"), ("Fausnaugh23", "J/ApJ/956/108")]:
        try:
            tabs = vizier.query_region(sc, radius=60 * u.arcsec, catalog=cid)
            if tabs and len(tabs[0]) > 0:
                r0 = tabs[0][0]
                nm = str(r0["Name"]) if "Name" in r0.colnames else str(r0[0])
                tp_s = str(r0["Type"]) if "Type" in r0.colnames else ""
                matches.append(f"{cname}:{nm}({tp_s})")
        except Exception:
            pass

    # Determine disposition
    reasons = []
    if float(row["inv_1d"]) >= 0.70 * float(row["score_1d"]) and float(row["score_1d"]) >= float(row["score_3d"]):
        reasons.append("high_inv_null")
    if near_edge and img_snr < 12.0:
        reasons.append("sector_edge_ramp")
    if near_orbit_gap and float(row["host_df"] if "host_df" in row else host_df) < 0.02:
        reasons.append(f"post_orbit_gap_settling({min_gap_dist:.2f}d)")
    if post_earthshine and img_snr < 12.0:
        reasons.append(f"post_earthshine({local_sky_exc:.0f})")
    if dipole_ratio >= 0.60:
        reasons.append(f"pointing_dipole({dipole_ratio:.2f})")
    if img_snr < 4.5:
        reasons.append(f"weak_bda_snr({img_snr:.1f})")
    if comp_df > 0.04 and comp_df > 0.45 * abs(host_df):
        reasons.append(f"compstar_focus({comp_df:.3f})")

    if reasons:
        disp = "REJECTED:" + ",".join(reasons)
    elif matches:
        disp = "KNOWN_ASTROP:" + ";".join(matches)
    else:
        disp = "HIGH_PRIORITY_CANDIDATE"

    return {
        "disposition": disp,
        "near_edge": near_edge,
        "local_sky_exc_eps": round(local_sky_exc, 1),
        "bda_pk_eps": round(pk_pos, 2),
        "bda_neg_eps": round(pk_neg, 2),
        "bda_snr": round(img_snr, 2),
        "dipole_ratio": round(dipole_ratio, 2),
        "comp_df": round(comp_df, 4),
        "host_df": round(host_df, 4),
        "catalog_matches": matches,
    }


def main() -> None:
    ap = argparse.ArgumentParser(description="Run TESS Cycles 5-8 blind galaxy transient discovery sweep (v5.0).")
    ap.add_argument("--run-dir", type=Path, default=ROOT / "runs" / "cycles5to8")
    ap.add_argument("--n-targets", type=int, default=400, help="Number of top-priority Cycles 5-8 galaxy-sectors to scan")
    ap.add_argument("--workers", type=int, default=6, help="Concurrent MAST TESSCut download threads")
    ap.add_argument("--thresh", type=float, default=5.6, help="Frozen detection trigger threshold")
    ap.add_argument("--ckpt-1d", type=Path, default=ROOT / "checkpoints" / "loop_1d_large_10k_hybrid.pt")
    ap.add_argument("--ckpt-cube", type=Path, default=ROOT / "checkpoints" / "loop_cube_base_10k.pt")
    ap.add_argument("--run-cube-all", action="store_true", help="Run 3D AstroLoopCube on every galaxy (else on pre-triggers >= 4.2)")
    ap.add_argument("--device", type=str, default="cpu", help="Device for sweep inference (default cpu: zero Metal GPU contention with training!)")
    ap.add_argument("--harvest-dir", type=Path, default=ROOT / "data" / "pretrain_shards_v51" / "galaxies_c58", help="Stream quiet galaxies into v5.1 pretraining shards")
    ap.add_argument("--harvest-shard-size", type=int, default=128)
    ap.add_argument("--no-harvest", action="store_true")
    args = ap.parse_args()

    args.run_dir.mkdir(parents=True, exist_ok=True)
    targets_csv = args.run_dir / "targets.csv"
    results_csv = args.run_dir / "sweep_results.csv"
    cand_cube_dir = args.run_dir / "candidate_cubes"

    df_targets = build_cycles5to8_target_list(targets_csv, max_rows=max(args.n_targets, 5000))
    df_targets = deduplicate_spatial_targets(df_targets, sep_arcsec=15.0)
    df_sub = df_targets.head(args.n_targets).copy()

    # Load Benchmark v2 coordinates for strict 0.08 deg leakage exclusion during v5.1 shard harvesting!
    excl_coords: SkyCoord | None = None
    bench_manifest = ROOT / "data" / "benchmark_v2" / "benchmark_v2_manifest.json"
    if bench_manifest.exists():
        bm = json.loads(bench_manifest.read_text())
        b_ras = [r["ra"] for r in bm.get("real_sne", [])] + [r["ra"] for r in bm.get("quiet_galaxies", [])]
        b_decs = [r["dec"] for r in bm.get("real_sne", [])] + [r["dec"] for r in bm.get("quiet_galaxies", [])]
        if b_ras:
            excl_coords = SkyCoord(b_ras, b_decs, unit="deg")

    harvest_enabled = not args.no_harvest
    harvest_seq_cfg = SequenceFeatureConfig(n_channels=18)
    harvest_cube_cfg = CubeFeatureConfig(token_features=6)
    harvest_seq_buf: list[dict[str, Any]] = []
    harvest_cube_buf: list[dict[str, Any]] = []
    harvest_shard_idx = 0
    harvest_total = 0
    if harvest_enabled:
        args.harvest_dir.mkdir(parents=True, exist_ok=True)
        existing_h = sorted(args.harvest_dir.glob("gal_seq_shard_*.npz"))
        harvest_shard_idx = len(existing_h)
        for hp in existing_h:
            with np.load(hp, allow_pickle=False) as hd:
                harvest_total += int(hd["x"].shape[0])
        print(f"v5.1 Galaxy Harvesting enabled -> {args.harvest_dir} (existing={harvest_total} tiles in {harvest_shard_idx} shards).", flush=True)

    done_ids: set[str] = set()
    # Track sector-timestamp coincidences (catches Sector 76-style spacecraft settling bursts!)
    sec_time_counts: dict[tuple[int, float], int] = {}
    survivors_path = args.run_dir / "vetted_survivors.json"
    survivors: list[dict[str, Any]] = json.loads(survivors_path.read_text()) if survivors_path.exists() else []
    for s_old in survivors:
        key_st = (int(s_old.get("sector", 0)), round(float(s_old.get("t_peak", 0.0)) * 2.0) / 2.0)
        sec_time_counts[key_st] = sec_time_counts.get(key_st, 0) + 1

    if results_csv.exists():
        prev = pd.read_csv(results_csv)
        done_ids = set(prev["cube_id"].astype(str))
        print(f"Resuming sweep: {len(done_ids)}/{len(df_sub)} galaxy-sectors already scanned.", flush=True)

    m1 = load_checkpoint(args.ckpt_1d, device_str=args.device)
    mc = load_checkpoint(args.ckpt_cube, device_str=args.device) if args.ckpt_cube.exists() else None
    det1 = AstroLoop1DDetector(m1, fast_loops=2, deep_loops=6, refine_thresh=3.5, lin_weight=0.45, use_30m_vetoes=True)
    detc = (
        AstroLoopCubeDetector(mc, fast_loops=2, deep_loops=4, refine_thresh=6.5, off_nuclear_only=True, use_30m_vetoes=True)
        if mc is not None
        else None
    )
    vizier = Vizier(vizier_server="vizier.cfa.harvard.edu", row_limit=10, timeout=20)

    fieldnames = [
        "cube_id", "glade_id", "ra", "dec", "sector", "dL_mpc", "Kmag", "status",
        "score_1d", "inv_1d", "disp_1d", "score_3d", "inv_3d",
        "t_peak", "duration_days", "peak_mag", "x_px", "y_px", "offset_arcsec", "track",
        "disposition", "bda_snr", "dipole_ratio", "catalog_matches",
    ]
    write_hdr = not results_csv.exists()

    pending = [row for _, row in df_sub.iterrows() if str(row["cube_id"]) not in done_ids]
    print(f"Scanning {len(pending)} Cycles 5-8 galaxy-sectors (thresh={args.thresh}, workers={args.workers})...", flush=True)

    def _download(row):
        cid = str(row["cube_id"])
        cube = fetch_tesscut_cube(
            ra=float(row["RAJ2000"]),
            dec=float(row["DEJ2000"]),
            sector=int(row["sector"]),
            cube_id=cid,
            size=17,
            cache_dir=None,
            retries=2,
        )
        if cube is not None:
            cube = standardize_cube_30m(cube)
        return row, cube

    t0 = time.time()
    n_ok, n_trig_pos, n_trig_inv, n_trig_disp = 0, 0, 0, 0
    n_harvest_new = 0

    with open(results_csv, "a", newline="") as f_csv:
        writer = csv.DictWriter(f_csv, fieldnames=fieldnames)
        if write_hdr:
            writer.writeheader()
            f_csv.flush()

        # Prefetch in streaming batches so MPS GPU stays busy while downloads run in background threads
        with concurrent.futures.ThreadPoolExecutor(max_workers=args.workers) as ex:
            it = iter(pending)
            in_flight: set[concurrent.futures.Future] = set()
            for _ in range(args.workers + 2):
                nxt = next(it, None)
                if nxt is None:
                    break
                in_flight.add(ex.submit(_download, nxt))

            while in_flight:
                done_futs, in_flight = concurrent.futures.wait(
                    in_flight, return_when=concurrent.futures.FIRST_COMPLETED
                )
                for fut in done_futs:
                    row, cube = fut.result()
                    cid = str(row["cube_id"])
                    if cube is None or len(cube.time) < 35:
                        writer.writerow({
                            "cube_id": cid, "glade_id": int(row["GLADE+"]), "ra": float(row["RAJ2000"]),
                            "dec": float(row["DEJ2000"]), "sector": int(row["sector"]), "dL_mpc": float(row["dL"]),
                            "Kmag": float(row["Kmag"]), "status": "no_data",
                        })
                        f_csv.flush()
                        continue

                    n_ok += 1
                    e_pos = det1.detect(cube, sign=1)
                    e_neg = det1.detect(cube, sign=-1)
                    # Displaced-sky twin (+4 px in x, clamped inside cutout)
                    tx, ty = cube.target_xy
                    disp_x = tx + 4.0 if tx + 4.0 <= 12.5 else tx - 4.0
                    cube_disp = dataclasses.replace(cube, target_xy=(disp_x, ty))
                    e_disp = det1.detect(cube_disp, sign=1)

                    s_pos = float(e_pos[0].score) if e_pos else 0.0
                    s_neg = float(e_neg[0].score) if e_neg else 0.0
                    s_disp = float(e_disp[0].score) if e_disp else 0.0

                    sc_pos, sc_neg = 0.0, 0.0
                    ec_pos = []
                    if detc is not None and (args.run_cube_all or s_pos >= 4.5):
                        ec_pos = detc.detect(cube, sign=1)
                        sc_pos = float(ec_pos[0].score * 0.50) if ec_pos else 0.0
                        if sc_pos >= args.thresh:
                            ec_neg = detc.detect(cube, sign=-1)
                            sc_neg = float(ec_neg[0].score * 0.50) if ec_neg else 0.0

                    best_ev = None
                    if e_pos and s_pos >= sc_pos:
                        best_ev = e_pos[0]
                    elif ec_pos:
                        best_ev = ec_pos[0]

                    if s_pos >= args.thresh or sc_pos >= args.thresh:
                        n_trig_pos += 1
                    if s_neg >= args.thresh or sc_neg >= args.thresh:
                        n_trig_inv += 1
                    if s_disp >= args.thresh:
                        n_trig_disp += 1

                    rec: dict[str, Any] = {
                        "cube_id": cid,
                        "glade_id": int(row["GLADE+"]),
                        "ra": round(float(row["RAJ2000"]), 5),
                        "dec": round(float(row["DEJ2000"]), 5),
                        "sector": int(row["sector"]),
                        "dL_mpc": round(float(row["dL"]), 1),
                        "Kmag": round(float(row["Kmag"]), 2),
                        "status": "ok",
                        "score_1d": round(s_pos, 2),
                        "inv_1d": round(s_neg, 2),
                        "disp_1d": round(s_disp, 2),
                        "score_3d": round(sc_pos, 2),
                        "inv_3d": round(sc_neg, 2),
                        "t_peak": round(best_ev.t_peak, 3) if best_ev else 0.0,
                        "duration_days": round(best_ev.duration_days, 2) if best_ev else 0.0,
                        "peak_mag": round(best_ev.peak_mag, 2) if best_ev else 0.0,
                        "x_px": round(best_ev.x_px, 2) if best_ev else 8.0,
                        "y_px": round(best_ev.y_px, 2) if best_ev else 8.0,
                        "offset_arcsec": best_ev.offset_arcsec if best_ev else 0.0,
                        "track": best_ev.track if best_ev else "",
                        "disposition": "",
                        "bda_snr": "",
                        "dipole_ratio": "",
                        "catalog_matches": "",
                    }

                    if s_pos >= args.thresh or sc_pos >= args.thresh:
                        save_cube_npz(cube, cand_cube_dir / f"{cid}.npz")
                        vet = vet_survivor(cube, rec, vizier)
                        # Cross-galaxy sector-timestamp coincidence guard (catches spacecraft settling bursts!)
                        key_st = (int(rec["sector"]), round(float(rec["t_peak"]) * 2.0) / 2.0)
                        sec_time_counts[key_st] = sec_time_counts.get(key_st, 0) + 1
                        if sec_time_counts[key_st] >= 2 and str(vet["disposition"]).startswith("HIGH_PRIORITY"):
                            vet["disposition"] = f"REJECTED:sector_coincident_epoch(S{rec['sector']}@{key_st[1]:.1f},n={sec_time_counts[key_st]})"
                        rec["disposition"] = vet["disposition"]
                        rec["bda_snr"] = vet.get("bda_snr", "")
                        rec["dipole_ratio"] = vet.get("dipole_ratio", "")
                        rec["catalog_matches"] = ";".join(vet.get("catalog_matches", []))
                        survivors.append({**rec, "vet": vet})
                        survivors_path.write_text(json.dumps(survivors, indent=2))
                        print(
                            f"  >>> TRIGGER {cid} (dL={rec['dL_mpc']}Mpc, S{rec['sector']:02d}): "
                            f"1D={s_pos:.2f} (inv {s_neg:.2f}, disp {s_disp:.2f}) | 3D={sc_pos:.2f} | "
                            f"T~{rec['peak_mag']:.1f} | {rec['disposition']}",
                            flush=True,
                        )
                    elif harvest_enabled and s_pos < 4.5 and s_neg < 4.5 and sc_pos < 4.5:
                        # Leakage-safe v5.1 shard harvesting of quiet Cycles 5-8 galaxies!
                        is_excl = False
                        if excl_coords is not None:
                            g_sc = SkyCoord(float(row["RAJ2000"]), float(row["DEJ2000"]), unit="deg")
                            if float(np.min(g_sc.separation(excl_coords).deg)) < 0.08:
                                is_excl = True
                        if not is_excl:
                            h_clean = prepare_difference_cube(cube, sign=1, apply_v5_cpm=True)
                            s_f = extract_full_sector_sequence(cube, cfg=harvest_seq_cfg, sign=1, clean=h_clean) if h_clean is not None else None
                            c_f = extract_spatiotemporal_cube(cube, cfg=harvest_cube_cfg, sign=1, clean=h_clean) if h_clean is not None else None
                            if s_f is not None and c_f is not None:
                                harvest_seq_buf.append(
                                    {
                                        "x": s_f["x"].astype(np.float16),
                                        "times": s_f["times"].astype(np.float32),
                                        "mask": s_f["mask"].astype(np.uint8),
                                        "ch0_scale_eps": float(s_f["ch0_scale_eps"]),
                                        "cube_id": cid,
                                    }
                                )
                                harvest_cube_buf.append(
                                    {
                                        "tokens": c_f["tokens"].astype(np.float16),
                                        "times": c_f["times"].astype(np.float32),
                                        "coords": c_f["coords"].astype(np.float16),
                                        "is_outer": c_f["is_outer"].astype(np.bool_),
                                        "mask": c_f["mask"].astype(np.uint8),
                                        "cube_id": cid,
                                    }
                                )
                                n_harvest_new += 1
                                harvest_total += 1
                                if len(harvest_seq_buf) >= args.harvest_shard_size:
                                    save_feature_shard(
                                        harvest_seq_buf, harvest_cube_buf, args.harvest_dir, harvest_shard_idx, prefix="gal_"
                                    )
                                    harvest_seq_buf, harvest_cube_buf = [], []
                                    harvest_shard_idx += 1
                                    gc.collect()

                    writer.writerow(rec)
                    f_csv.flush()

                    if n_ok % 25 == 0:
                        el = time.time() - t0
                        ms = check_memory_guard(min_avail_gb=10.0, hard_abort_gb=6.0, tag="sweep")
                        print(
                            f"  [progress {n_ok}/{len(pending)}] pos={n_trig_pos} inv={n_trig_inv} disp={n_trig_disp} "
                            f"harvest={harvest_total} (+{n_harvest_new}) | {el:.0f}s ({n_ok / max(el, 0.1):.2f} gal/s) | {format_memory_status(ms)}",
                            flush=True,
                        )

                while len(in_flight) < args.workers + 2:
                    nxt = next(it, None)
                    if nxt is None:
                        break
                    in_flight.add(ex.submit(_download, nxt))

    if harvest_enabled and harvest_seq_buf:
        save_feature_shard(harvest_seq_buf, harvest_cube_buf, args.harvest_dir, harvest_shard_idx, prefix="gal_")
        harvest_shard_idx += 1

    survivors_path.write_text(json.dumps(survivors, indent=2))
    summary = {
        "scanned_ok": n_ok,
        "triggers_pos": n_trig_pos,
        "triggers_inv": n_trig_inv,
        "triggers_disp": n_trig_disp,
        "harvested_v51_total": harvest_total,
        "harvested_v51_new": n_harvest_new,
        "high_priority": [s for s in survivors if str(s.get("disposition", "")).startswith("HIGH_PRIORITY")],
        "known_astrop": [s for s in survivors if str(s.get("disposition", "")).startswith("KNOWN_ASTROP")],
        "elapsed_sec": round(time.time() - t0, 1),
    }
    (args.run_dir / "sweep_summary.json").write_text(json.dumps(summary, indent=2))
    print("\n=== CYCLES 5-8 BLIND SWEEP SUMMARY ===", flush=True)
    print(json.dumps({k: (len(v) if isinstance(v, list) else v) for k, v in summary.items()}, indent=2), flush=True)


if __name__ == "__main__":
    main()
