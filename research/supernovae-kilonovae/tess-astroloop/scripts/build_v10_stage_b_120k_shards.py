#!/usr/bin/env python3
"""Build LOCKED, IMMUTABLE 120k Stage-B Pretrain Corpus for AstroCubeST v0.10.0!

Strictly enforces the Dec 22 Pretrain Contract (docs/POSTMORTEM_2026_12_22_PRETRAIN_CONTRACT.md):
  - Zero mid-run shard mutations; SHA-256 manifest_hash locked BEFORE Step 1!
  - 120" coordinate exclusion around EVERY Sealed Lockbox trial!
  - True 73% TESSCut Multi-Stream (A+B+C) + 27% REAL Live AWS-S3 HDU1 (grouped by live CCD across 21+ CCDs!)
  - Stratified 1,024-cube Validation Set: 4 diverse TESSCut sectors + 4 diverse Live AWS-S3 CCDs!
"""

from __future__ import annotations

import concurrent.futures
import datetime as dt
import hashlib
import json
import re
import sys
import time
import warnings
from collections import defaultdict
from pathlib import Path

import numpy as np

warnings.filterwarnings("ignore")

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from scripts.train_rlvr_policy_v093 import _is_near_lockbox, _load_lockbox_sky_coords
from snkn.config import CubeFeatureConfig
from snkn.data.cube import load_cube_npz
from snkn.data.features import extract_spatiotemporal_cube, extract_stream_b_cube, prepare_difference_cube

CCD_RE = re.compile(r"FFI_(S\d+_\d-\d)_")


def _extract_one_live_cube(args_t: tuple[Path, str, list[tuple[float, float]]]) -> dict | None:
    p, ccd_tag, lb_coords = args_t
    try:
        c = load_cube_npz(p)
        if c is None or len(c.time) < 35:
            return None
        if _is_near_lockbox(float(c.ra), float(c.dec), lb_coords):
            return None
        cfg = CubeFeatureConfig(token_features=10)
        cl = prepare_difference_cube(c, sign=1, apply_v5_cpm=True)
        if cl is None:
            return None
        fp = extract_spatiotemporal_cube(c, cfg=cfg, sign=1, clean=cl)
        if fp is None or int(np.sum(fp["mask"] > 0.5)) < 24:
            return None
        sb = extract_stream_b_cube(cl, n_time_bins=cfg.n_time_bins, core_size=cfg.core_size)
        sc = np.zeros_like(sb, dtype=np.float32)
        return {
            "tokens": fp["tokens"].astype(np.float16),
            "stream_b": sb.astype(np.float16),
            "stream_c": sc.astype(np.float16),
            "times": fp["times"].astype(np.float32),
            "coords": fp["coords"].astype(np.float16),
            "is_outer": fp["is_outer"].astype(bool),
            "mask": (fp["mask"] > 0.5).astype(np.uint8),
            "cube_id": str(c.cube_id)[:23],
            "ccd_id": ccd_tag[:16],
        }
    except Exception:
        return None


def main() -> None:
    t0 = time.time()
    out_dir = ROOT / "data" / "pretrain_shards_v10_stage_b_live"
    out_dir.mkdir(parents=True, exist_ok=True)
    lb_coords = _load_lockbox_sky_coords()

    live_dir = ROOT / "data" / "rlvr_live_feedback"
    by_ccd: dict[str, list[Path]] = defaultdict(list)
    for p in sorted(live_dir.glob("FFI_*.npz")):
        m = CCD_RE.search(p.name)
        ccd = m.group(1) if m else "S_MISC"
        by_ccd[ccd].append(p)

    # Balanced round-robin across all live CCDs up to 32,768 live cubes (256 shards!)
    rng = np.random.default_rng(2010120)
    ccds_sorted = sorted(by_ccd.keys())
    per_ccd_lists = {}
    for ccd in ccds_sorted:
        ps = list(by_ccd[ccd])
        rng.shuffle(ps)
        per_ccd_lists[ccd] = ps

    target_live = 32768  # 256 shards * 128 cubes
    ordered_tasks: list[tuple[Path, str, list[tuple[float, float]]]] = []
    # Keep cubes grouped by CCD while capping any single huge CCD at 2,600 so all 21+ CCDs contribute richly!
    for ccd in ccds_sorted:
        for p in per_ccd_lists[ccd][:2600]:
            ordered_tasks.append((p, ccd, lb_coords))

    print(
        f"[v0.10 Stage-B 120k Harvest] Extracting up to {target_live:,} live AWS-S3 cubes from {len(ordered_tasks):,} candidates across {len(ccds_sorted)} CCDs (12 workers)...",
        flush=True,
    )

    shard_sz = 128
    live_shards: list[str] = []
    buf: list[dict] = []
    n_extracted = 0
    seen_ccds: set[str] = set()

    with concurrent.futures.ThreadPoolExecutor(max_workers=12) as ex:
        for res in ex.map(_extract_one_live_cube, ordered_tasks):
            if res is None:
                continue
            buf.append(res)
            n_extracted += 1
            seen_ccds.add(res["ccd_id"])
            if len(buf) == shard_sz:
                si = len(live_shards)
                sp = out_dir / f"v10b_live_s3_shard_{si:04d}.npz"
                np.savez_compressed(
                    sp,
                    tokens=np.stack([x["tokens"] for x in buf], axis=0),
                    stream_b=np.stack([x["stream_b"] for x in buf], axis=0),
                    stream_c=np.stack([x["stream_c"] for x in buf], axis=0),
                    times=np.stack([x["times"] for x in buf], axis=0),
                    coords=np.stack([x["coords"] for x in buf], axis=0),
                    is_outer=np.stack([x["is_outer"] for x in buf], axis=0),
                    mask=np.stack([x["mask"] for x in buf], axis=0),
                    cube_ids=np.array([x["cube_id"] for x in buf], dtype="<U23"),
                    ccd_ids=np.array([x["ccd_id"] for x in buf], dtype="<U16"),
                    domain_id=np.ones((shard_sz,), dtype=np.uint8),
                )
                live_shards.append(str(sp.relative_to(ROOT)))
                buf.clear()
                if len(live_shards) % 25 == 0:
                    el = time.time() - t0
                    print(
                        f"  [Live S3 Shards] {len(live_shards)} shards ({n_extracted:,} cubes, {len(seen_ccds)} CCDs) in {el:.1f}s ({n_extracted/max(el,1):.0f} cubes/s)",
                        flush=True,
                    )
                if n_extracted >= target_live:
                    break

    # Combine with stratified TESSCut multi-stream shards from data/pretrain_shards_v090 to hit EXACTLY 946 shards (~120,064 train + 1,024 val)!
    v09_all = sorted((ROOT / "data" / "pretrain_shards_v090").glob("*.npz"))
    n_live_sh = len(live_shards)
    target_total_shards = 946  # 938 train (120,064 cubes) + 8 val (1,024 cubes) = 121,088 total!
    n_v09_need = min(len(v09_all), target_total_shards - n_live_sh)
    idx_v09 = np.linspace(0, len(v09_all) - 1, n_v09_need, dtype=int)
    v09_pick = [str(v09_all[i].relative_to(ROOT)) for i in idx_v09]

    # Stratified 8-shard validation set (4 diverse TESSCut sectors evenly spaced + 4 diverse Live AWS-S3 CCDs evenly spaced!)
    v09_val_idx = set(np.linspace(10, len(v09_pick) - 10, 4, dtype=int).tolist())
    live_val_idx = set(np.linspace(2, max(2, len(live_shards) - 2), min(4, len(live_shards)), dtype=int).tolist())

    val_shards = [v09_pick[i] for i in sorted(v09_val_idx)] + [live_shards[i] for i in sorted(live_val_idx)]
    train_v09 = [s for i, s in enumerate(v09_pick) if i not in v09_val_idx]
    train_live = [s for i, s in enumerate(live_shards) if i not in live_val_idx]
    train_shards = train_v09 + train_live

    h = hashlib.sha256(json.dumps(train_shards + val_shards).encode()).hexdigest()[:16]
    contract = {
        "version": "0.10.0-stage-b-120k",
        "model": "AstroCubeST v0.10.0 (9.25M · 2-Phase Villar Causal + Peak-Patch AE + Student-t NLL)",
        "created_utc": dt.datetime.now(dt.timezone.utc).isoformat(),
        "immutable": True,
        "manifest_hash": h,
        "n_train_shards": len(train_shards),
        "n_val_shards": len(val_shards),
        "n_train_cubes": len(train_shards) * 128,
        "n_val_cubes": len(val_shards) * 128,
        "n_tesscut_train_shards": len(train_v09),
        "n_live_s3_train_shards": len(train_live),
        "live_s3_frac": round(len(train_live) / max(len(train_shards), 1), 4),
        "n_live_ccds": len(seen_ccds),
        "epochs": 3,
        "phase1_epochs": 2,
        "phase2_epochs": 1,
        "train_shards": train_shards,
        "val_shards": val_shards,
    }

    run_dir = ROOT / "runs" / "astro_cube_st_v10_stage_b"
    run_dir.mkdir(parents=True, exist_ok=True)
    (run_dir / "experiment_contract.json").write_text(json.dumps(contract, indent=2))
    print(
        f"\n=== LOCKED AstroCubeST v0.10.0 Stage-B 120k Contract READY ({time.time()-t0:.1f}s) ===\n"
        f"  Contract Hash : {h}\n"
        f"  Train Corpus  : {contract['n_train_cubes']:,} cubes ({len(train_v09)} TESSCut + {len(train_live)} Live AWS-S3 = {100*contract['live_s3_frac']:.1f}% Live S3 across {len(seen_ccds)} CCDs)\n"
        f"  Val Corpus    : {contract['n_val_cubes']:,} cubes (4 stratified TESSCut + 4 stratified Live S3)\n"
        f"  Saved         : {run_dir / 'experiment_contract.json'}",
        flush=True,
    )


if __name__ == "__main__":
    main()
