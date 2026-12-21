#!/usr/bin/env python3
"""Harvest v0.7.0 Cross-Sector Static References & 2D Gaia DR3 Spatial Priors.

For every cube in:
  - data/benchmark_v2/cubes/ (Dev + Lockbox cubes for apples-to-apples cross-sector & Gaia evaluation!)
  - data/v071_finetune/ (296 real 2018-2026 TNS SNe + 277 hard negatives + 14 held-out Audit SNe)
  - Newly mined Phase 3 untargeted hard negatives & variable stars from runs/discovery_hub.db

Fetches & caches in `data/v070_sidecars/`:
  1. `gaia_priors_cache.json`: 2D Gaia DR3 foreground-star & variable-star source tables (CfA VizieR mirror)
  2. `crossref/<cube_id>.npz`: WCS-aligned quiet alternate-sector static reference + per-pixel RMS map
     (strictly requiring |ref_sector - sector| >= 3 so an active SN never contaminates its own reference!)
  3. `phase3_hard_negs/`: up to 45 newly mined Phase 3 untargeted false-positive & variable-star cubes!

Zero label leakage: only fetches static Gaia DR3 catalog & quiet alternate TESS sector images.
"""

from __future__ import annotations

import argparse
import concurrent.futures
import json
import sqlite3
import sys
import threading
import time
import warnings
from pathlib import Path
from typing import Any

import astropy.units as u
import numpy as np
from astropy.coordinates import SkyCoord
from astroquery.mast import Tesscut
from astroquery.vizier import Vizier

warnings.filterwarnings("ignore")
Tesscut.TIMEOUT = 45

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from snkn.data.cross_sector import build_cross_sector_reference
from snkn.data.cube import CutoutCube, load_cube_npz, save_cube_npz, standardize_cube_30m
from snkn.data.tess_ingest import fetch_tesscut_cube
from snkn.hub import TokenBucketRateLimiter


def _query_gaia_box(ra: float, dec: float, limiter: TokenBucketRateLimiter) -> list[dict[str, Any]]:
    sc = SkyCoord(ra, dec, unit="deg")
    for srv in ("vizier.cfa.harvard.edu", "vizier.cds.unistra.fr"):
        limiter.acquire()
        try:
            v = Vizier(columns=["RA_ICRS", "DE_ICRS", "Gmag", "Plx", "PM", "VarFlag"], row_limit=40)
            v.VIZIER_SERVER = srv
            v.TIMEOUT = 20
            res = v.query_region(sc, radius=180 * u.arcsec, catalog="I/355/gaiadr3")
            if not res:
                return []
            tab = res[0]
            out = []
            for r in tab:
                d = {}
                for k in ("RA_ICRS", "DE_ICRS", "Gmag", "Plx", "PM", "VarFlag"):
                    if k in tab.colnames:
                        val = r[k]
                        if hasattr(val, "item"):
                            try:
                                val = val.item()
                            except Exception:
                                val = str(val)
                        if isinstance(val, float) and not np.isfinite(val):
                            val = None
                        d[k] = val if (val is None or isinstance(val, (int, float, str, bool))) else str(val)
                out.append(d)
            return out
        except Exception:
            time.sleep(0.5)
    return []


def _fetch_crossref_for_cube(
    cube_path: Path,
    out_npz: Path,
    mast_limiter: TokenBucketRateLimiter,
) -> tuple[str, bool, str]:
    cid = cube_path.stem
    if out_npz.exists():
        return cid, True, "cached"
    cube = load_cube_npz(cube_path)
    if cube is None:
        return cid, False, "bad_cube"
    cube30 = standardize_cube_30m(cube) if len(cube.time) > 1600 else cube
    if cube30 is None:
        return cid, False, "bad_std"

    # If cube lacks wcs_hdr (e.g. older benchmark_v2 cubes), skip cross-sector gracefully
    if not (isinstance(cube30.meta, dict) and cube30.meta.get("wcs_hdr")):
        return cid, False, "no_wcs"

    sc = SkyCoord(float(cube30.ra), float(cube30.dec), unit="deg")
    mast_limiter.acquire()
    try:
        tab = Tesscut.get_sectors(coordinates=sc)
    except Exception:
        return cid, False, "get_sectors_err"
    if tab is None or len(tab) == 0:
        return cid, False, "no_sectors"

    sec = int(cube30.sector)
    # Strictly require |ref_sec - sec| >= 3 (~82+ days apart) so an active SN never contaminates its own reference!
    alt_secs = sorted({int(r["sector"]) for r in tab if abs(int(r["sector"]) - sec) >= 3})
    if not alt_secs:
        return cid, False, "no_alt_sector"

    # Prefer same-orientation Cycle revisit (mod 26 or closest prior sector)
    alt_secs.sort(key=lambda s: (0 if (s - sec) % 26 == 0 else 1, abs(s - sec)))
    for ref_sec in alt_secs[:2]:
        mast_limiter.acquire()
        try:
            ref_raw = fetch_tesscut_cube(float(cube30.ra), float(cube30.dec), sector=ref_sec, cube_id=f"{cid}_refS{ref_sec}", size=17, retries=1)
            if ref_raw is None:
                continue
            ref30 = standardize_cube_30m(ref_raw)
            if ref30 is None:
                continue
            xref = build_cross_sector_reference(cube30, ref30)
            if xref is None:
                continue
            out_npz.parent.mkdir(parents=True, exist_ok=True)
            np.savez_compressed(
                out_npz,
                ref_static=xref.ref_static_aligned.astype(np.float32),
                ref_rms=xref.ref_rms_aligned.astype(np.float32),
                ref_sector=np.int32(xref.ref_sector),
                corr_static=np.float32(xref.corr_static),
                flux_scale=np.float32(xref.flux_scale),
                flux_offset=np.float32(xref.flux_offset),
            )
            return cid, True, f"S{ref_sec}(r={xref.corr_static:.3f})"
        except Exception:
            continue
    return cid, False, "align_failed"


def _mine_phase3_hard_negatives(out_dir: Path, mast_limiter: TokenBucketRateLimiter, max_n: int = 45) -> list[dict[str, Any]]:
    """Download newly discovered Phase 3 untargeted false-positive & variable-star cubes for v0.7.0 training!"""
    out_dir.mkdir(parents=True, exist_ok=True)
    db_path = ROOT / "runs" / "discovery_hub.db"
    con = sqlite3.connect(str(db_path))
    rows = con.execute(
        "SELECT cube_id, ra, dec, sector, disposition, score_3d FROM detections "
        "WHERE tier='tier5_untargeted_superstamp' "
        "AND (disposition='VETTED_INSTRUMENTAL' OR disposition='VETTED_FOREGROUND_STAR' OR disposition LIKE 'KNOWN_VAR%' OR disposition LIKE 'REJECTED:compstar_focus%' OR disposition LIKE 'REJECTED:sub_threshold%') "
        "ORDER BY CASE WHEN disposition='VETTED_INSTRUMENTAL' THEN 0 WHEN disposition LIKE 'KNOWN_VAR%' THEN 1 ELSE 2 END, score_3d DESC "
        "LIMIT ?",
        (max_n,),
    ).fetchall()
    con.close()

    mined: list[dict[str, Any]] = []
    for cid, ra, dec, sec, disp, s3 in rows:
        p = out_dir / f"{cid}.npz"
        is_var = disp.startswith("KNOWN_VAR") or disp == "VETTED_FOREGROUND_STAR"
        if p.exists():
            mined.append({"cube_id": cid, "path": str(p.relative_to(ROOT)), "sector": int(sec), "ra": float(ra), "dec": float(dec), "is_var": is_var, "disposition": disp})
            continue
        mast_limiter.acquire()
        try:
            c = fetch_tesscut_cube(float(ra), float(dec), sector=int(sec), cube_id=cid, size=17, retries=1)
            c30 = standardize_cube_30m(c) if c is not None else None
            if c30 is not None:
                save_cube_npz(c30, p)
                mined.append({"cube_id": cid, "path": str(p.relative_to(ROOT)), "sector": int(sec), "ra": float(ra), "dec": float(dec), "is_var": is_var, "disposition": disp})
        except Exception:
            continue
    return mined


def main() -> None:
    ap = argparse.ArgumentParser(description="Harvest v0.7.0 Cross-Sector References, Gaia DR3 2D Priors & Phase 3 Hard Negatives.")
    ap.add_argument("--workers", type=int, default=8)
    ap.add_argument("--mast-rate", type=float, default=2.2)
    ap.add_argument("--vizier-rate", type=float, default=2.5)
    ap.add_argument("--max-p3-neg", type=int, default=45)
    args = ap.parse_args()

    side_dir = ROOT / "data" / "v070_sidecars"
    xref_dir = side_dir / "crossref"
    p3_dir = side_dir / "phase3_hard_negs"
    gaia_cache_path = side_dir / "gaia_priors_cache.json"
    side_dir.mkdir(parents=True, exist_ok=True)

    mast_lim = TokenBucketRateLimiter(rate_per_sec=args.mast_rate, burst=6, name="mast_v070")
    viz_lim = TokenBucketRateLimiter(rate_per_sec=args.vizier_rate, burst=6, name="viz_v070")

    print("=== Phase 1/3: Mining newly discovered Phase 3 untargeted hard negatives & variable stars ===", flush=True)
    p3_negs = _mine_phase3_hard_negatives(p3_dir, mast_lim, max_n=args.max_p3_neg)
    (side_dir / "phase3_hard_negs_manifest.json").write_text(json.dumps(p3_negs, indent=2))
    print(f"  Mined {len(p3_negs)} Phase 3 real-sky hard negative / variable star cubes!", flush=True)

    # Collect ALL unique cubes across benchmark_v2, v071_finetune, and phase3_hard_negs
    cube_entries: list[tuple[str, Path, float, float]] = []
    seen_cids: set[str] = set()

    def _add_path(p: Path) -> None:
        if not p.exists() or p.stem in seen_cids:
            return
        c = load_cube_npz(p)
        if c is None:
            return
        seen_cids.add(p.stem)
        cube_entries.append((p.stem, p, float(c.ra), float(c.dec)))

    for p in sorted((ROOT / "data" / "benchmark_v2" / "cubes").glob("*.npz")):
        _add_path(p)
    m_ft = json.loads((ROOT / "data" / "v071_finetune" / "v071_finetune_manifest.json").read_text())
    for grp in ("real_sne", "hard_negatives", "audit_sne"):
        for r in m_ft.get(grp, []):
            _add_path(ROOT / r["path"])
    for r in p3_negs:
        _add_path(ROOT / r["path"])

    print(f"\n=== Phase 2/3: Harvesting Gaia DR3 2D Spatial Priors for {len(cube_entries)} unique cubes ===", flush=True)
    gaia_cache: dict[str, list[dict[str, Any]]] = json.loads(gaia_cache_path.read_text()) if gaia_cache_path.exists() else {}
    todo_gaia = [e for e in cube_entries if e[0] not in gaia_cache]
    lock = threading.Lock()
    done_g = 0
    t0 = time.time()

    def _gaia_worker(ent: tuple[str, Path, float, float]) -> None:
        nonlocal done_g
        cid, _, ra, dec = ent
        rows = _query_gaia_box(ra, dec, viz_lim)
        with lock:
            gaia_cache[cid] = rows
            done_g += 1
            if done_g % 80 == 0 or done_g == len(todo_gaia):
                gaia_cache_path.write_text(json.dumps(gaia_cache))
                print(f"  [Gaia DR3] {done_g}/{len(todo_gaia)} ({done_g/max(time.time()-t0,1):.1f}/s) | cached={len(gaia_cache)}", flush=True)

    if todo_gaia:
        with concurrent.futures.ThreadPoolExecutor(max_workers=args.workers) as pool:
            list(pool.map(_gaia_worker, todo_gaia))
    gaia_cache_path.write_text(json.dumps(gaia_cache))

    print(f"\n=== Phase 3/3: Harvesting Cross-Sector Quiet Static References (|dSec|>=3) for {len(cube_entries)} cubes ===", flush=True)
    ok_x, skip_no_wcs, fail_x = 0, 0, 0
    done_x = 0
    t1 = time.time()

    def _xref_worker(ent: tuple[str, Path, float, float]) -> None:
        nonlocal ok_x, skip_no_wcs, fail_x, done_x
        cid, p, _, _ = ent
        _, ok, msg = _fetch_crossref_for_cube(p, xref_dir / f"{cid}.npz", mast_lim)
        with lock:
            done_x += 1
            if ok:
                ok_x += 1
            elif msg == "no_wcs":
                skip_no_wcs += 1
            else:
                fail_x += 1
            if done_x % 60 == 0 or done_x == len(cube_entries):
                print(
                    f"  [CrossRef] {done_x}/{len(cube_entries)} ({done_x/max(time.time()-t1,1):.1f}/s) "
                    f"| aligned={ok_x} | no_wcs={skip_no_wcs} | unavail={fail_x}",
                    flush=True,
                )

    with concurrent.futures.ThreadPoolExecutor(max_workers=args.workers) as pool:
        list(pool.map(_xref_worker, cube_entries))

    summary = {
        "n_cubes_total": len(cube_entries),
        "n_p3_hard_negs": len(p3_negs),
        "n_gaia_cached": len(gaia_cache),
        "n_crossref_aligned": ok_x,
        "n_no_wcs": skip_no_wcs,
        "n_crossref_unavail": fail_x,
    }
    (side_dir / "v070_sidecars_summary.json").write_text(json.dumps(summary, indent=2))
    print(f"=== v0.7.0 Sidecar Harvest Complete: {json.dumps(summary)} ===", flush=True)


if __name__ == "__main__":
    main()
