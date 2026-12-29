#!/usr/bin/env python3
"""Build Locked Stage-A Diagnostic Corpus for AstroCubeST v0.10.0 (70% TESSCut A+B+C + 30% Live AWS-S3 Grouped by CCD).

Creates:
  - data/pretrain_shards_v10_live/live_s3_ccd_shard_XXXX.npz (strictly Lockbox-disjoint 120" exclusion,
    sorted/grouped by live CCD so every training minibatch contains natural Villar same-CCD causal triplets!)
  - runs/astro_cube_st_v10_stage_a/stage_a_manifest.json (locked train/val shard list + SHA-256 contract hash!)
"""

from __future__ import annotations

import concurrent.futures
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
from scripts.train_v070_snkn import V070SidecarStore, extract_stream_c_cube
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
        sc = np.zeros_like(sb, dtype=np.float32)  # live AWS-S3 cubes carry exact HDU1 noise/straps in A+B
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
    out_dir = ROOT / "data" / "pretrain_shards_v10_live"
    out_dir.mkdir(parents=True, exist_ok=True)
    lb_coords = _load_lockbox_sky_coords()

    # Group live AWS-S3 cubes by exact (sector, camera, ccd) so shards naturally group same-CCD cubes!
    live_dir = ROOT / "data" / "rlvr_live_feedback"
    by_ccd: dict[str, list[Path]] = defaultdict(list)
    for p in sorted(live_dir.glob("FFI_*.npz")):
        m = CCD_RE.search(p.name)
        ccd = m.group(1) if m else "S_MISC"
        by_ccd[ccd].append(p)

    # Take up to 420 evenly spaced cubes per CCD to hit ~4,000+ diverse live AWS-S3 cubes across all scanned CCDs
    rng = np.random.default_rng(2010)
    ordered_tasks: list[tuple[Path, str, list[tuple[float, float]]]] = []
    for ccd in sorted(by_ccd.keys()):
        ps = list(by_ccd[ccd])
        rng.shuffle(ps)
        for p in ps[:260]:
            ordered_tasks.append((p, ccd, lb_coords))

    target_live = 4096  # 32 shards * 128 cubes (exact ~30% of 13,312 Stage-A corpus!)
    ordered_tasks = ordered_tasks[: int(target_live * 1.25)]
    print(f"[v0.10 Stage-A Harvest] Extracting up to {target_live} live AWS-S3 cubes across {len(by_ccd)} CCDs...", flush=True)

    extracted: list[dict] = []
    with concurrent.futures.ThreadPoolExecutor(max_workers=10) as ex:
        for res in ex.map(_extract_one_live_cube, ordered_tasks):
            if res is not None:
                extracted.append(res)
                if len(extracted) >= target_live:
                    break

    # Sort extracted cubes by ccd_id so each 128-cube shard preserves strong same-CCD triplet grouping!
    extracted.sort(key=lambda d: d["ccd_id"])
    live_shards: list[str] = []
    shard_sz = 128
    n_sh = len(extracted) // shard_sz
    for si in range(n_sh):
        chunk = extracted[si * shard_sz : (si + 1) * shard_sz]
        sp = out_dir / f"live_s3_ccd_shard_{si:04d}.npz"
        np.savez_compressed(
            sp,
            tokens=np.stack([x["tokens"] for x in chunk], axis=0),
            stream_b=np.stack([x["stream_b"] for x in chunk], axis=0),
            stream_c=np.stack([x["stream_c"] for x in chunk], axis=0),
            times=np.stack([x["times"] for x in chunk], axis=0),
            coords=np.stack([x["coords"] for x in chunk], axis=0),
            is_outer=np.stack([x["is_outer"] for x in chunk], axis=0),
            mask=np.stack([x["mask"] for x in chunk], axis=0),
            cube_ids=np.array([x["cube_id"] for x in chunk], dtype="<U23"),
            ccd_ids=np.array([x["ccd_id"] for x in chunk], dtype="<U16"),
            domain_id=np.ones((shard_sz,), dtype=np.uint8),  # 1 = Live AWS-S3 HDU1
        )
        live_shards.append(str(sp.relative_to(ROOT)))

    # Select 72 stratified v0.9.0 TESSCut multi-stream shards (9,216 cubes -> ~70% TESSCut, ~30% Live AWS-S3!)
    v09_all = sorted((ROOT / "data" / "pretrain_shards_v090").glob("*.npz"))
    idx_v09 = np.linspace(0, len(v09_all) - 1, 74, dtype=int)
    v09_pick = [str(v09_all[i].relative_to(ROOT)) for i in idx_v09]

    # Reserve 2 TESSCut + 2 Live AWS-S3 shards (512 cubes!) strictly for Stage-A validation!
    val_shards = v09_pick[-2:] + live_shards[-2:]
    train_shards = v09_pick[:-2] + live_shards[:-2]

    manifest_body = {
        "version": "0.10.0-stage-a",
        "train_shards": train_shards,
        "val_shards": val_shards,
        "n_train_cubes": len(train_shards) * 128,
        "n_val_cubes": len(val_shards) * 128,
        "live_s3_frac": round(len(live_shards[:-2]) / max(len(train_shards), 1), 3),
        "n_live_ccds": len(set(x["ccd_id"] for x in extracted)),
    }
    h = hashlib.sha256(json.dumps(train_shards + val_shards).encode()).hexdigest()[:16]
    manifest_body["manifest_hash"] = h

    run_dir = ROOT / "runs" / "astro_cube_st_v10_stage_a"
    run_dir.mkdir(parents=True, exist_ok=True)
    (run_dir / "stage_a_manifest.json").write_text(json.dumps(manifest_body, indent=2))
    print(
        f"[v0.10 Stage-A Ready in {time.time()-t0:.1f}s] hash={h} | "
        f"Train={manifest_body['n_train_cubes']:,} cubes ({len(train_shards)} shards, {100*manifest_body['live_s3_frac']:.1f}% Live AWS-S3 across {manifest_body['n_live_ccds']} CCDs) | "
        f"Val={manifest_body['n_val_cubes']} cubes!",
        flush=True,
    )


if __name__ == "__main__":
    main()
