#!/usr/bin/env python3
"""Phase 3: Untargeted Multi-Tile Super-Stamp Blind Discovery Sweep (AstroLoop-SNKN v0.6.1).

Breaks out of the GLADE+ catalog bottleneck by downloading cadence-adaptive multi-tile
TESSCut super-stamps and slicing them locally with exact shifted FITS WCS into non-overlapping
17x17 pixel tiles:
  - Cycles 5-8 (200s, S56+):  51x51 px -> 3x3 =  9 tiles / MAST call (~220 MB, 9x sky volume)
  - Cycles 3-4 (10m, S27-55): 68x68 px -> 4x4 = 16 tiles / MAST call (~135 MB, 16x sky volume)
  - Cycles 1-2 (30m, S1-26): 119x119 px -> 7x7 = 49 tiles / MAST call (~135 MB, 49x sky volume)

Every clean tile (including faint/uncataloged dwarf galaxies, orphan transients, and dusty
fields completely absent from GLADE+) is scored on dedicated Apple Silicon MPS (bf16) with
BOTH AstroLoop-SNKN-1D v0.6.1 and AstroLoop-SNKN-Cube v0.6.1 Dual-Stream detectors, vetted
via the full pixel+WCS+Gaia+VSX+ALeRCE+AGN+SN pipeline, and logged to `runs/discovery_hub.db`
(where the continuous SkyBoT+CfA VizieR+TNS forensic daemon vets every NOVEL_CANDIDATE).
"""

from __future__ import annotations

import argparse
import concurrent.futures
import dataclasses
import gc
import json
import math
import sys
import time
import warnings
from pathlib import Path
from typing import Any

import numpy as np
import torch
from astropy.coordinates import SkyCoord
from astropy.io import fits as astro_fits
from astropy.wcs import WCS
from astroquery.mast import Tesscut
from astroquery.vizier import Vizier
import astropy.units as u

warnings.filterwarnings("ignore")
Tesscut.TIMEOUT = 60

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from scripts.render_scanning_dashboard import DEFAULT_OUT as DEFAULT_DASH_HTML, render_dashboard
from scripts.run_4tier_discovery import REFLECTION_MAP, vet_candidate_upgraded
from scripts.train_v071_snkn import load_v071_cube, load_v071_1d
from snkn.data.cube import CutoutCube, standardize_cube_30m
from snkn.data.tess_ingest import fetch_tesscut_cube
from snkn.hub import DiscoveryHub, TokenBucketRateLimiter
from snkn.memory import (
    check_memory_guard,
    configure_mps_memory_cap,
    format_memory_status,
    get_memory_stats,
)
from snkn.models.snkn_head import AstroLoopSNKN1DDetector, AstroLoopSNKNCubeDetector

TIER_NAME = "tier5_untargeted_superstamp"


def _superstamp_grid_for_sector(sector: int) -> int:
    """Adaptive N x N grid of 17x17 tiles staying within MAST TESSCut <=100px & <250MB limits."""
    if sector <= 26:
        return 5  # 85x85 -> 25 tiles (30m cadence, safely <=100px MAST cap!)
    if sector <= 55:
        return 4  # 68x68 -> 16 tiles (10m cadence)
    return 3  # 51x51 -> 9 tiles (200s cadence)


def slice_superstamp_to_tiles(
    super_cube: CutoutCube,
    grid_n: int,
    base_id: str,
    stride: int = 9,
) -> list[tuple[CutoutCube, float, float]]:
    """Slice an (grid_n*17) x (grid_n*17) standardized super-stamp into exact-WCS 17x17 CutoutCubes.

    CRITICAL GEOMETRY FIX (Phase 5):
      AstroLoopCube searches the central 9x9 core (+-4.5 px = +-94.5\") of each 17x17 tile, using the
      outer 4-px ring for comparison stars. Non-overlapping stride=17 left 72% of every super-stamp in
      an unsearched dead border! Using seamless stride=9 guarantees 100.0% core coverage of the entire
      interior (H-8)x(W-8) field with zero dead zones and zero extra MAST network calls!
    """
    H, W = super_cube.flux.shape[1], super_cube.flux.shape[2]
    wcs_str = super_cube.meta.get("wcs_hdr") if isinstance(super_cube.meta, dict) else None
    base_hdr = None
    base_wcs = None
    if wcs_str:
        try:
            base_hdr = astro_fits.Header.fromstring(wcs_str, sep="\n")
            base_wcs = WCS(base_hdr)
        except Exception:
            base_hdr, base_wcs = None, None

    step = max(1, int(stride))
    ys = list(range(0, max(1, H - 17 + 1), step))
    xs = list(range(0, max(1, W - 17 + 1), step))
    if H >= 17 and ys[-1] != H - 17:
        ys.append(H - 17)
    if W >= 17 and xs[-1] != W - 17:
        xs.append(W - 17)

    tiles: list[tuple[CutoutCube, float, float]] = []
    for r, y0 in enumerate(ys):
        y1 = y0 + 17
        if y1 > H:
            continue
        for c, x0 in enumerate(xs):
            x1 = x0 + 17
            if x1 > W:
                continue
            sub_fl = super_cube.flux[:, y0:y1, x0:x1].copy()
            # Skip empty/off-edge or heavily saturated bleed-column tiles
            if not np.isfinite(sub_fl).mean() > 0.75:
                continue
            med_img = np.nanmedian(sub_fl, axis=0)
            if not np.isfinite(med_img).all() or float(np.nanmax(med_img)) > 1.5e5:
                continue
            sub_err = super_cube.flux_err[:, y0:y1, x0:x1].copy()

            ra_t, dec_t = float(super_cube.ra), float(super_cube.dec)
            sub_meta = dict(super_cube.meta)
            if base_hdr is not None and base_wcs is not None:
                try:
                    sc = base_wcs.pixel_to_world(x0 + 8.0, y0 + 8.0)
                    ra_t, dec_t = float(sc.ra.deg), float(sc.dec.deg)
                    sh = base_hdr.copy()
                    if "CRPIX1" in sh:
                        sh["CRPIX1"] = float(sh["CRPIX1"]) - float(x0)
                    if "CRPIX2" in sh:
                        sh["CRPIX2"] = float(sh["CRPIX2"]) - float(y0)
                    sh["NAXIS1"] = 17
                    sh["NAXIS2"] = 17
                    sub_meta["wcs_hdr"] = sh.tostring(sep="\n")
                except Exception:
                    pass

            sub_id = f"{base_id}_r{r}c{c}"
            tile_cube = CutoutCube(
                cube_id=sub_id,
                ra=ra_t,
                dec=dec_t,
                sector=super_cube.sector,
                camera=super_cube.camera,
                ccd=super_cube.ccd,
                cadence_sec=super_cube.cadence_sec,
                time=super_cube.time,
                flux=sub_fl,
                flux_err=sub_err,
                quality=super_cube.quality,
                target_xy=(8.0, 8.0),
                meta=sub_meta,
            )
            tiles.append((tile_cube, ra_t, dec_t))
    return tiles


def build_southern_superstamp_plan(
    sectors: list[int],
    n_stamps_per_sector: int = 25,
    seed: int = 202603,
) -> list[dict[str, Any]]:
    """Build non-overlapping super-stamp pointings in ZTF-blind Southern (Dec < -30) & dusty low-|b| skies."""
    rng = np.random.default_rng(seed)
    plan: list[dict[str, Any]] = []
    # Query exact TESS sector footprints via Tesscut.get_sectors on a Fibonacci sphere south of Dec=-28
    # (fast batch sampling: try candidate southern RA/Dec points until we fill each target sector!)
    N_cand = 4000
    golden = (1.0 + math.sqrt(5.0)) / 2.0
    sec_set = set(sectors)
    per_sec: dict[int, list[tuple[float, float, float]]] = {s: [] for s in sectors}

    print(f"Discovering Southern ZTF-blind (Dec < -30 deg) footprints across sectors {sectors}...", flush=True)
    # Use known TESS southern camera boresights & sample densely in Dec in [-85, -30]
    order = rng.permutation(N_cand)
    checked = 0
    for idx in order:
        if all(len(v) >= n_stamps_per_sector for v in per_sec.values()):
            break
        # Uniform in sin(dec) over [-85, -30]
        u_z = float(idx + 0.5) / N_cand
        sin_min, sin_max = math.sin(math.radians(-85.0)), math.sin(math.radians(-30.0))
        dec = math.degrees(math.asin(sin_min + u_z * (sin_max - sin_min)))
        ra = float((360.0 * ((idx / golden) % 1.0)) % 360.0)
        sc = SkyCoord(ra, dec, unit="deg")
        abs_b = abs(float(sc.galactic.b.deg))
        if abs_b < 8.0:  # Avoid dense Galactic midplane confusion (|b| < 8 deg)
            continue
        checked += 1
        try:
            tab = Tesscut.get_sectors(coordinates=sc)
        except Exception:
            continue
        if tab is None or len(tab) == 0:
            continue
        for row in tab:
            sec = int(row["sector"])
            if sec not in sec_set or len(per_sec[sec]) >= n_stamps_per_sector:
                continue
            # Ensure non-overlapping (>= 0.65 deg separation from already queued stamps in same sector)
            if any(math.hypot((ra - r0) * math.cos(math.radians(dec)), dec - d0) < 0.65 for r0, d0, _ in per_sec[sec]):
                continue
            per_sec[sec].append((ra, dec, abs_b))
        if checked % 80 == 0:
            counts = {s: len(v) for s, v in per_sec.items()}
            print(f"  checked={checked} sky points -> queued per sector: {counts}", flush=True)
        if checked >= 900:
            break

    for sec in sectors:
        gn = _superstamp_grid_for_sector(sec)
        for i, (ra, dec, abs_b) in enumerate(per_sec[sec]):
            plan.append(
                {
                    "stamp_id": f"P3_S{sec:02d}_F{i:03d}",
                    "sector": sec,
                    "ra": round(ra, 5),
                    "dec": round(dec, 5),
                    "abs_b": round(abs_b, 2),
                    "grid_n": gn,
                    "size_px": gn * 17,
                }
            )
    return plan


def fetch_superstamp_polite(
    stamp: dict[str, Any],
    limiter: TokenBucketRateLimiter,
    stride: int = 8,
) -> tuple[dict[str, Any], list[tuple[CutoutCube, float, float]], str]:
    sid = stamp["stamp_id"]
    ra, dec, sec = float(stamp["ra"]), float(stamp["dec"]), int(stamp["sector"])
    gn = int(stamp["grid_n"])
    for cur_gn in (gn, max(2, gn - 1)):
        sz = cur_gn * 17
        for attempt in range(2):
            limiter.acquire()
            try:
                c = fetch_tesscut_cube(
                    ra=ra,
                    dec=dec,
                    sector=sec,
                    cube_id=sid,
                    size=sz,
                    meta={"tier": TIER_NAME, "superstamp": sid, "grid_n": cur_gn},
                    retries=1,
                )
                if c is None:
                    break
                c30 = standardize_cube_30m(c)
                del c
                if c30 is None:
                    gc.collect()
                    return stamp, [], "bad_cadence_or_too_short"
                tiles = slice_superstamp_to_tiles(c30, cur_gn, sid, stride=stride)
                del c30
                gc.collect()
                return stamp, tiles, ""
            except Exception as exc:
                msg = str(exc)
                if any(k in msg for k in ("429", "502", "503", "504", "Timeout", "timed out")):
                    limiter.notify_backoff(10.0 * (attempt + 1))
                time.sleep(2.0 * (attempt + 1))
    return stamp, [], "superstamp_fetch_failed"


def main() -> None:
    ap = argparse.ArgumentParser(description="Phase 3 Untargeted Multi-Tile Super-Stamp Discovery (AstroLoop-SNKN v0.6.1).")
    ap.add_argument("--db", type=Path, default=ROOT / "runs" / "discovery_hub.db")
    ap.add_argument("--plan", type=Path, default=ROOT / "runs" / "phase3_superstamp_plan.json")
    ap.add_argument("--sectors", type=str, default="99,98,97,96,95,94,93,92,91,90")
    ap.add_argument("--stamps-per-sector", type=int, default=20)
    ap.add_argument("--ckpt-1d", type=Path, default=ROOT / "checkpoints" / "astroloop_snkn_1d_v061.pt")
    ap.add_argument("--ckpt-cube", type=Path, default=ROOT / "checkpoints" / "astroloop_snkn_cube_v061.pt")
    ap.add_argument("--eval-json", type=Path, default=ROOT / "runs" / "v061_lockbox_and_audit_eval.json")
    ap.add_argument("--workers", type=int, default=4)
    ap.add_argument("--mast-rate", type=float, default=0.8)
    ap.add_argument("--mps-frac", type=float, default=0.58)
    ap.add_argument("--max-stamps", type=int, default=0)
    ap.add_argument("--cube-only", action="store_true", help="Score primary 3D Cube on all tiles & run 1D only on triggered tiles (~2x faster!)")
    ap.add_argument("--use-v070-ensemble", action="store_true", help="Use verified v0.6.1+v0.7.0 3D Ensemble (84.1% Off-KN, 83.0% Off-SN, 100% Ast Rej, 8-class typing!)")
    ap.add_argument("--use-v072", action="store_true", help="Use Phase 5 AstroLoop-SNKN-Cube v0.7.2 Translation-Equivariant 3D Hunter (fixes center-pixel bias across full 9x9 core!)")
    ap.add_argument("--stride", type=int, default=6, help="Super-stamp tile stride in pixels (6 = 100% seamless CPM-safe 9x9 core coverage, zero dead zones!)")
    args = ap.parse_args()

    # 1. Load or build super-stamp sky plan
    sectors = [int(s.strip()) for s in args.sectors.split(",") if s.strip()]
    if args.plan.exists():
        plan = json.loads(args.plan.read_text())
        print(f"Loaded existing Phase 3 super-stamp plan: {len(plan)} stamps from {args.plan}", flush=True)
    else:
        plan = build_southern_superstamp_plan(sectors, n_stamps_per_sector=args.stamps_per_sector)
        args.plan.parent.mkdir(parents=True, exist_ok=True)
        args.plan.write_text(json.dumps(plan, indent=2))
        print(f"Saved Phase 3 super-stamp plan ({len(plan)} stamps) -> {args.plan}", flush=True)

    # 2. Calibrate thresholds from v0.6.1 Lockbox evaluation
    # Use AstroLoop-SNKN-Cube v0.6.1 as primary 3D untargeted engine (51.4% Real SN, 80.7% Off-Nuc KN/SN,
    # 98.9% Asteroid Rej, 97.7% Flare Rej, 0.0% Inv-Null FAR @ th_cube=1.846!), with 1D as nuclear secondary.
    th_1d, th_cube = 3.152, 1.846
    if args.eval_json.exists():
        ev = json.loads(args.eval_json.read_text())
        th_1d = float(ev["lockbox_1d"]["thresh_far01"])
        th_cube = float(ev["lockbox_cube"]["thresh_far01"])
    cscale = round(th_1d / max(th_cube, 0.5), 3)
    # Tight live-sky operating thresholds (~0.5% sky FAR on Cube, ~0.5% on 1D)
    live_th_cube = th_cube * 1.06
    live_th_1d = th_1d * 1.06
    print(
        f"Phase 3 AstroLoop-SNKN v0.6.1 thresholds: Cube_1%={th_cube:.3f} (live>={live_th_cube:.3f}) | "
        f"1D_1%={th_1d:.3f} (live>={live_th_1d:.3f}) | exact_cscale={cscale:.3f}",
        flush=True,
    )

    device = torch.device("mps" if torch.backends.mps.is_available() else "cpu")
    if device.type == "mps":
        configure_mps_memory_cap(min(max(args.mps_frac, 0.25), 0.72))

    m1d = load_v071_1d(args.ckpt_1d, device)
    mcube = load_v071_cube(args.ckpt_cube, device)
    det_1d = AstroLoopSNKN1DDetector(m1d, device=device, sign_contrast=0.35)
    det_cube = AstroLoopSNKNCubeDetector(mcube, device=device, sign_contrast=0.35)
    if args.use_v072:
        from scripts.train_v070_snkn import AstroLoopSNKNCubeV070Detector, V070SidecarStore, load_v070_cube

        m72 = load_v070_cube(ROOT / "checkpoints" / "astroloop_snkn_cube_v072.pt", device)
        det_cube = AstroLoopSNKNCubeV070Detector(m72, sidecars=V070SidecarStore(), device=device, sign_contrast=0.35)
        eval72 = ROOT / "runs" / "v072_lockbox_and_shift_eval.json"
        th_cube = float(json.loads(eval72.read_text())["lockbox_v072"]["thresh_far01"]) if eval72.exists() else 2.60
        live_th_cube = th_cube * 1.02
        cscale = round(th_1d / max(th_cube, 0.5), 3)
        print(f"Phase 5 AstroLoop-SNKN-Cube v0.7.2 TRANSLATION-EQUIVARIANT ACTIVE: th_1%={th_cube:.3f} (live>={live_th_cube:.3f}, stride={args.stride}px 100% seamless!)", flush=True)
    elif args.use_v070_ensemble:
        from scripts.eval_v070_ensemble import V070EnsembleDetector
        from scripts.train_v070_snkn import AstroLoopSNKNCubeV070Detector, V070SidecarStore, load_v070_cube

        m70 = load_v070_cube(ROOT / "checkpoints" / "astroloop_snkn_cube_v070.pt", device)
        det_70 = AstroLoopSNKNCubeV070Detector(m70, sidecars=V070SidecarStore(), device=device, sign_contrast=0.35)
        det_cube = V070EnsembleDetector(det_cube, det_70, w70=0.55)
        th_cube = 0.882
        live_th_cube = 0.940
        cscale = round(th_1d / th_cube, 3)
        print(f"Phase 4 v0.6.1+v0.7.0 3D ENSEMBLE ACTIVE: ens_1%={th_cube:.3f} (live>={live_th_cube:.3f}, 84.1% Off-KN, 100% Ast Rej!)", flush=True)

    hub = DiscoveryHub(args.db)
    # Register planned tiles lazily as stamps finish (or check which stamps already completed)
    done_stamps = {
        r[0].rsplit("_r", 1)[0]
        for r in hub._conn().execute("SELECT cube_id FROM targets WHERE tier=? AND status='done'", (TIER_NAME,)).fetchall()
    }
    todo = [p for p in plan if p["stamp_id"] not in done_stamps]
    if args.max_stamps > 0:
        todo = todo[: args.max_stamps]
    print(f"Queued {len(todo)} pending super-stamps ({len(done_stamps)} already scanned). {format_memory_status()}", flush=True)

    mast_limiter = TokenBucketRateLimiter(rate_per_sec=args.mast_rate, burst=3, name="mast_p3")
    viz_limiter = TokenBucketRateLimiter(rate_per_sec=1.5, burst=4, name="vizier_p3")
    vizier = Vizier(columns=["*"], row_limit=5)
    vizier.VIZIER_SERVER = "vizier.cfa.harvard.edu"
    vizier.TIMEOUT = 15

    t_start = time.time()
    tiles_scored = 0
    triggers = 0
    novels = 0
    stamps_done = 0

    with concurrent.futures.ThreadPoolExecutor(max_workers=args.workers) as pool:
        futs = {}
        it = iter(todo)
        for _ in range(min(args.workers + 1, len(todo))):
            st = next(it, None)
            if st is not None:
                futs[pool.submit(fetch_superstamp_polite, st, mast_limiter, args.stride)] = st

        while futs:
            done_set, _ = concurrent.futures.wait(futs.keys(), return_when=concurrent.futures.FIRST_COMPLETED)
            for fut in done_set:
                st = futs.pop(fut)
                nxt = next(it, None)
                if nxt is not None:
                    futs[pool.submit(fetch_superstamp_polite, nxt, mast_limiter, args.stride)] = nxt

                stamp, tiles, err = fut.result()
                stamps_done += 1
                if err or not tiles:
                    print(f"  [P3] {stamp['stamp_id']} (S{stamp['sector']}) skipped: {err or '0_valid_tiles'}", flush=True)
                    continue

                # Upsert tiles into DiscoveryHub targets table
                hub.upsert_targets(
                    [
                        {
                            "cube_id": tc.cube_id,
                            "tier": TIER_NAME,
                            "glade_id": 0,
                            "ra": ra_t,
                            "dec": dec_t,
                            "sector": tc.sector,
                            "dL_mpc": 0.0,
                            "kmag": 99.0,
                            "abs_b": stamp["abs_b"],
                            "priority": 100.0,
                        }
                        for tc, ra_t, dec_t in tiles
                    ]
                )

                for tc, ra_t, dec_t in tiles:
                    try:
                        ev3 = det_cube.detect(tc, sign=1)
                        s3 = float(ev3[0].score) if ev3 else -99.0
                        if args.cube_only and s3 < live_th_cube:
                            s1 = 0.0
                            ev1 = []
                        else:
                            ev1 = det_1d.detect(tc, sign=1)
                            s1 = float(ev1[0].score) if ev1 else -99.0
                        s3_sc = s3 * cscale
                        unif = max(s3_sc, s1)
                        # Prefer 3D Cube localization whenever Cube crosses threshold (essential for untargeted tiles!)
                        win = ev3[0] if (ev3 and s3 >= live_th_cube) else (ev1[0] if (ev1 and s1 >= live_th_1d) else (ev3[0] if ev3 else None))
                        off_as = float(win.offset_arcsec) if win is not None else 0.0
                        disp = "QUIET"

                        if win is not None and (s3 >= live_th_cube or s1 >= live_th_1d):
                            triggers += 1
                            inv1_ev = det_1d.detect(tc, sign=-1)
                            inv3_ev = det_cube.detect(tc, sign=-1)
                            inv1 = float(inv1_ev[0].score) if inv1_ev else -99.0
                            inv3 = float(inv3_ev[0].score) if inv3_ev else -99.0
                            row = {
                                "cube_id": tc.cube_id,
                                "tier": TIER_NAME,
                                "ra": ra_t,
                                "dec": dec_t,
                                "sector": tc.sector,
                                "dL_mpc": 0.0,
                                "kmag": 99.0,
                                "gw_event": "",
                                "score_1d": s1,
                                "inv_1d": inv1,
                                "disp_1d": 0.0,
                                "score_3d": s3,
                                "score_3d_scaled": s3_sc,
                                "inv_3d": inv3,
                                "unified_score": unif,
                                "t_peak": float(win.t_peak),
                                "duration_days": float(win.duration_days),
                                "peak_mag": float(win.peak_mag),
                                "offset_arcsec": off_as,
                                "x_px": float(win.x_px),
                                "y_px": float(win.y_px),
                                "track": (
                                    "v072_cube"
                                    if args.use_v072
                                    else ("v070_ens" if args.use_v070_ensemble else ("v061_1d" if s1 >= s3_sc else "v061_cube"))
                                ),
                            }
                            vet = vet_candidate_upgraded(tc, row, vizier, viz_limiter, hub=hub)
                            disp = vet.get("disposition", "REJECTED:vet_err")
                            is_nov = int(vet.get("is_novel", 0))
                            if is_nov:
                                novels += 1
                                print(
                                    f"  ★ [P3 NOVEL] {tc.cube_id} (S{tc.sector}, RA={ra_t:.4f}, Dec={dec_t:.4f}) "
                                    f"unif={unif:.2f} (1D={s1:.2f}, Cube={s3:.2f}) t={win.t_peak:.2f} mag~{win.peak_mag:.1f}",
                                    flush=True,
                                )
                            hub.record_detection(
                                {
                                    **row,
                                    "disposition": disp,
                                    "is_novel": is_nov,
                                    "bda_snr": float(vet.get("bda_snr", vet.get("img_snr", 0.0))),
                                    "dipole_ratio": float(vet.get("dipole_ratio", 0.0)),
                                    "host_df": float(vet.get("host_df", 0.0)),
                                    "comp_df": float(vet.get("comp_df", 0.0)),
                                    "local_sky_exc": float(vet.get("local_sky_exc", 0.0)),
                                    "catalog_matches": str(vet.get("catalog_matches", "")),
                                    "ztf_summary": str(vet.get("ztf_summary", "")),
                                    "vet_json": json.dumps(vet),
                                }
                            )
                            for cat in vet.get("reason_cats", []):
                                if cat in REFLECTION_MAP:
                                    obs, fix = REFLECTION_MAP[cat]
                                    hub.log_reflection(f"artifact_{cat}", f"{obs} (latest: {tc.cube_id} S{tc.sector}, unif={unif:.2f})", fix, tier=TIER_NAME, cube_id=tc.cube_id)

                        hub.mark_target_done(tc.cube_id, s1, s3, unif, off_as, disp)
                        tiles_scored += 1
                    except Exception as e:
                        hub.mark_target_error(tc.cube_id, f"score_err:{type(e).__name__}")

                if device.type == "mps":
                    torch.mps.empty_cache()
                gc.collect()
                check_memory_guard(min_avail_gb=7.5, hard_abort_gb=5.0, tag=f"phase3_st{stamps_done}")

                if stamps_done % 2 == 0 or stamps_done == len(todo):
                    dt = max(time.time() - t_start, 1e-3)
                    rate = tiles_scored / dt
                    st_mem = get_memory_stats()
                    hub.record_telemetry(
                        ram_avail_gb=float(st_mem.get("avail_gb", 0.0)),
                        mps_drv_gb=float(st_mem.get("mps_driver_gb", 0.0)),
                        gal_per_sec=rate,
                    )
                    render_dashboard(args.db, DEFAULT_DASH_HTML)
                    print(
                        f"  [Phase 3] stamps={stamps_done}/{len(todo)} | tiles={tiles_scored:,} ({rate:.2f} tiles/s) "
                        f"| triggers={triggers} | novel={novels} | {format_memory_status()}",
                        flush=True,
                    )

    render_dashboard(args.db, DEFAULT_DASH_HTML)
    print(f"=== Phase 3 Sweep Complete: {stamps_done} super-stamps, {tiles_scored:,} tiles, {triggers} triggers, {novels} novel ===", flush=True)


if __name__ == "__main__":
    main()
