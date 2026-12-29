#!/usr/bin/env python3
"""Harvest Strictly Lockbox- & Audit-Disjoint Real TESS Supernovae & Hard Sky Negatives for AstroLoop-SNKN v0.7.1.

Downloads 17x17 TESSCut cubes (standardized to 30m .npz) into data/v071_finetune/:
  1. real_sne/: ~305 real 2018-2026 classified TESS SNe (mag <= 18.2), strictly >= 0.10 deg from
     ALL Sealed Lockbox-Bench v2 targets AND all 15 Footprint Audit SNe (zero leakage!).
  2. hard_negatives/: ~280 real-sky hard instrumental & foreground-star false alarms mined directly
     from our 16,500+ galaxy sweep (runs/discovery_hub.db), strictly >= 0.10 deg from Lockbox.
  3. audit_sne/: The 15 real SNe from our 16,395-galaxy completeness audit (HELD-OUT blind eval set!).
"""

from __future__ import annotations

import argparse
import concurrent.futures
import json
import sqlite3
import sys
import time
import warnings
from pathlib import Path
from typing import Any

import numpy as np
from astropy.coordinates import SkyCoord
from astroquery.mast import Tesscut

warnings.filterwarnings("ignore")
Tesscut.TIMEOUT = 45

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from snkn.data.cube import save_cube_npz, standardize_cube_30m
from snkn.data.tess_ingest import fetch_tesscut_cube
from snkn.hub import TokenBucketRateLimiter


def load_strict_exclusions() -> tuple[SkyCoord | None, set[str]]:
    """Exclude ALL Sealed Lockbox-Bench v2 targets AND all 15 Footprint Audit SN names/coords."""
    ras, decs = [], []
    audit_names: set[str] = set()

    mp = ROOT / "data" / "benchmark_v2" / "benchmark_v2_manifest.json"
    if mp.exists():
        mdata = json.loads(mp.read_text())
        for key in ("real_sne", "quiet_galaxies"):
            ordered = sorted(mdata.get(key, []), key=lambda x: x["cube_id"])
            lock = [r for i, r in enumerate(ordered) if (i % 5) not in (0, 1, 2)]
            for r in lock:
                ras.append(float(r["ra"]))
                decs.append(float(r["dec"]))

    ap = ROOT / "runs" / "footprint_sn_completeness_audit.json"
    if ap.exists():
        adata = json.loads(ap.read_text())
        for r in adata.get("active_footprint_sne", []):
            audit_names.add(str(r["sn_name"]))
            ras.append(float(r["sn_ra"]))
            decs.append(float(r["sn_dec"]))

    excl = SkyCoord(ras, decs, unit="deg") if ras else None
    return excl, audit_names


def _is_excluded(ra: float, dec: float, excl: SkyCoord | None, min_deg: float = 0.10) -> bool:
    if excl is None or len(excl) == 0:
        return False
    sc = SkyCoord(ra, dec, unit="deg")
    return float(sc.separation(excl).deg.min()) < min_deg


def main() -> None:
    ap = argparse.ArgumentParser(description="Harvest v0.7.1 real TESS SNe + hard sky negatives.")
    ap.add_argument("--out-dir", type=Path, default=ROOT / "data" / "v071_finetune")
    ap.add_argument("--workers", type=int, default=8)
    ap.add_argument("--mast-rate", type=float, default=2.0)
    ap.add_argument("--max-hard-neg", type=int, default=280)
    args = ap.parse_args()

    for sub in ("real_sne", "hard_negatives", "audit_sne"):
        (args.out_dir / sub).mkdir(parents=True, exist_ok=True)

    excl, audit_names = load_strict_exclusions()
    limiter = TokenBucketRateLimiter(rate_per_sec=args.mast_rate, burst=args.workers, name="mast_v071")

    # 1. Build download queue: Real SNe (Lockbox- & Audit-disjoint!)
    pool_raw = json.loads((ROOT / "runs" / "v071_real_tess_sne_pool.json").read_text())
    sn_jobs: list[dict[str, Any]] = []
    for r in pool_raw:
        if r["name"] in audit_names or _is_excluded(float(r["ra"]), float(r["dec"]), excl):
            continue
        cid = f"V071SN_{r['name']}_S{int(r['sector']):02d}"
        sn_jobs.append(
            {
                "kind": "real_sne",
                "cube_id": cid,
                "ra": float(r["ra"]),
                "dec": float(r["dec"]),
                "sector": int(r["sector"]),
                "meta": {
                    "sn_name": r["name"],
                    "sn_type": r.get("type", "SN"),
                    "mag": float(r["mag"]),
                    "mjd_disc": float(r["mjd_disc"]),
                    "tpeak_btjd": float(r["mjd_disc"]) - 56999.5,
                    "source": r.get("source", "TNS"),
                },
            }
        )

    # 2. Build download queue: Real-sky hard negatives mined directly from discovery_hub.db!
    con = sqlite3.connect(str(ROOT / "runs" / "discovery_hub.db"))
    con.row_factory = sqlite3.Row
    neg_rows = [
        dict(r)
        for r in con.execute(
            """
            SELECT cube_id, tier, ra, dec, sector, unified_score, disposition, offset_arcsec
            FROM detections
            WHERE disposition LIKE 'REJECTED%'
               OR disposition IN ('VETTED_INSTRUMENTAL', 'VETTED_FOREGROUND_STAR', 'KNOWN_VAR_FG_STAR')
            ORDER BY unified_score DESC
            """
        ).fetchall()
    ]
    con.close()
    neg_jobs: list[dict[str, Any]] = []
    seen_neg: set[str] = set()
    for r in neg_rows:
        if len(neg_jobs) >= args.max_hard_neg:
            break
        cid = f"V071HNEG_{r['cube_id']}"
        if cid in seen_neg or _is_excluded(float(r["ra"]), float(r["dec"]), excl):
            continue
        seen_neg.add(cid)
        neg_jobs.append(
            {
                "kind": "hard_negatives",
                "cube_id": cid,
                "ra": float(r["ra"]),
                "dec": float(r["dec"]),
                "sector": int(r["sector"]),
                "meta": {
                    "orig_cube_id": r["cube_id"],
                    "tier": r["tier"],
                    "orig_score": float(r["unified_score"] or 0.0),
                    "disposition": str(r["disposition"]),
                },
            }
        )

    # 3. Build download queue: 15 Held-Out Footprint Audit SNe (for blind real-sky verification!)
    audit_raw = json.loads((ROOT / "runs" / "footprint_sn_completeness_audit.json").read_text())["active_footprint_sne"]
    audit_jobs: list[dict[str, Any]] = []
    for r in audit_raw:
        cid = f"AUDIT_{r['sn_name']}_S{int(r['sector']):02d}"
        audit_jobs.append(
            {
                "kind": "audit_sne",
                "cube_id": cid,
                "ra": float(r["sn_ra"]),
                "dec": float(r["sn_dec"]),
                "sector": int(r["sector"]),
                "meta": {
                    "sn_name": r["sn_name"],
                    "sn_type": r["sn_type"],
                    "mag": float(r["mag"]),
                    "mjd_disc": float(r["mjd_disc"]),
                    "tpeak_btjd": float(r["mjd_disc"]) - 56999.5,
                    "offset_arcsec": float(r["offset_arcsec"]),
                    "orig_cube_id": r["cube_id"],
                    "orig_unif": float(r["unified_score"]),
                },
            }
        )

    all_jobs = audit_jobs + sn_jobs + neg_jobs
    print(
        f"=== AstroLoop-SNKN v0.7.1 Fine-Tune Data Harvester ===\n"
        f"Queued: {len(sn_jobs)} Lockbox-disjoint real SNe + {len(neg_jobs)} real-sky hard negatives + {len(audit_jobs)} held-out audit SNe = {len(all_jobs)} cubes",
        flush=True,
    )

    def _fetch_one(job: dict[str, Any]) -> dict[str, Any] | None:
        out_p = args.out_dir / job["kind"] / f"{job['cube_id']}.npz"
        if out_p.exists():
            return dict(job, path=str(out_p.relative_to(ROOT)), cached=True)
        limiter.acquire()
        c = fetch_tesscut_cube(
            job["ra"], job["dec"], sector=job["sector"], cube_id=job["cube_id"], size=17, meta=job["meta"], retries=2
        )
        if c is None:
            return None
        c30 = standardize_cube_30m(c)
        if c30 is None or len(c30.time) < 40:
            return None
        save_cube_npz(c30, out_p)
        return dict(job, path=str(out_p.relative_to(ROOT)), cached=False)

    saved: dict[str, list[dict[str, Any]]] = {"real_sne": [], "hard_negatives": [], "audit_sne": []}
    t0 = time.time()
    done_n = 0
    with concurrent.futures.ThreadPoolExecutor(max_workers=args.workers) as pool:
        futs = [pool.submit(_fetch_one, j) for j in all_jobs]
        for f in concurrent.futures.as_completed(futs):
            done_n += 1
            res = f.result()
            if res is not None:
                saved[res["kind"]].append(res)
            if done_n % 40 == 0 or done_n == len(all_jobs):
                el = max(time.time() - t0, 1.0)
                print(
                    f"  [Harvest v0.7.1] {done_n}/{len(all_jobs)} ({done_n/el:.1f}/s) | "
                    f"real_sne={len(saved['real_sne'])} | hard_neg={len(saved['hard_negatives'])} | audit={len(saved['audit_sne'])}",
                    flush=True,
                )

    manifest_p = args.out_dir / "v071_finetune_manifest.json"
    manifest_p.write_text(json.dumps(saved, indent=2))
    print(f"=== Harvest Complete -> {manifest_p} ===", flush=True)


if __name__ == "__main__":
    main()
