#!/usr/bin/env python3
"""High-Throughput, Quality-Gated AstroLoop v0.6.0 Harvester (50k Pure v0.6.0 Cubes -> 100k Corpus).

Balanced sky & instrument mix closing every Wave 1 data gap while avoiding MAST 200s super-stamp stalls:
  - 76% Cycles 1-4 (S1-55) 85x85 (5x5 = 25 cubes/call, ~15-20 cubes/s!) — balanced across all 4 cameras,
    all 16 CCDs, North+South, and 30% dusty low-|b| (5-15 deg) crowded star fields!
  - 18% Cycles 5-8 (S56-96) 34x34 (2x2 = 4 cubes/call, tiny ~30 MB!) — 6.85-day half-orbits, Cam 1/4 Earthshine, low-|b|
  -  6% 54-day Cycle 8 Sector 97 17x17 (1 cube/call, ~18 MB — zero hangs!) — 54-day velocity-aberration regime
  (Plus ~4k-8k real galaxy-centered Cycles 5-8 / S97 / low-|b| cubes streaming in parallel from Phase 2!)

Strict 5-Gate Data Quality Filter on EVERY cube before sharding:
  1. Benchmark v2 angular exclusion (>= 0.08 deg from all 400 Dev+Lockbox coordinates)
  2. Saturation / CCD bloom rejection (max static pixel < 80,000 e-/s, median > -500)
  3. Coverage completeness (>= 65% valid time bins: >=166/256 for 1D, >=84/128 for Cube)
  4. Finite-tensor integrity (zero NaN/Inf in all 24 1D channels & 10 Cube features)
  5. Quiet-sky purity (p99.5 |ch0| < 18 sigma & p99.5 |core_flux| < 20 sigma: keeps real
     instrumental focus/pointing/Earthshine/strap physics while kicking out eclipsing binaries & real transients!)
"""

from __future__ import annotations

import argparse
import concurrent.futures
import gc
import json
import sys
import time
import warnings
from collections import Counter
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
from astropy.coordinates import SkyCoord
from astroquery.mast import Tesscut
from tess_stars2px import tess_stars2px_function_entry

warnings.filterwarnings("ignore")
Tesscut.TIMEOUT = 45  # Never let a hung MAST worker block a thread for 300s!

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from snkn.config import CubeFeatureConfig, SequenceFeatureConfig
from snkn.data.features import extract_full_sector_sequence, extract_spatiotemporal_cube, prepare_difference_cube
from snkn.data.tess_ingest import fetch_superstamp_tiles, fetch_tesscut_cube, save_feature_shard
from snkn.data.cube import standardize_cube_30m
from snkn.hub import TokenBucketRateLimiter
from snkn.memory import check_memory_guard, format_memory_status


def load_benchmark_exclusions() -> SkyCoord | None:
    mp = ROOT / "data" / "benchmark_v2" / "benchmark_v2_manifest.json"
    if not mp.exists():
        return None
    data = json.loads(mp.read_text())
    ras, decs = [], []

    def _scan(obj: Any) -> None:
        if isinstance(obj, list):
            for it in obj:
                _scan(it)
        elif isinstance(obj, dict):
            if "ra" in obj and "dec" in obj:
                ras.append(float(obj["ra"]))
                decs.append(float(obj["dec"]))
            else:
                for v in obj.values():
                    _scan(v)

    _scan(data)
    return SkyCoord(ras, decs, unit="deg") if ras else None


def sample_balanced_v060_plan(
    n_c14_stamps: int = 2300,  # x ~23 valid tiles = ~52,900 raw cubes (fast 85x85 30m/10m!)
    n_c58_stamps: int = 2800,  # x ~3.8 valid tiles = ~10,600 raw cubes (tiny 34x34 200s!)
    n_s97_stamps: int = 750,   # x 1 tile = ~750 raw cubes (17x17 54-day S97!)
    seed: int = 2060,
) -> list[dict[str, Any]]:
    """Build stratified all-sky pointing plan spanning Cycles 1-8, all cameras/CCDs, and 30% low-|b|."""
    rng = np.random.default_rng(seed)
    n_raw = 18000
    print(f"Sampling {n_raw:,} all-sky coordinates across TESS Sectors 1-97...", flush=True)
    ras = rng.uniform(0.0, 360.0, size=n_raw)
    decs = np.degrees(np.arcsin(rng.uniform(-1.0, 1.0, size=n_raw)))
    sc = SkyCoord(ras, decs, unit="deg")
    abs_b = np.abs(sc.galactic.b.deg)
    keep_b = abs_b >= 5.0
    ras, decs, abs_b = ras[keep_b], decs[keep_b], abs_b[keep_b]

    ids = np.arange(len(ras), dtype=np.int64)
    outID, _, _, outSec, outCam, outCcd, outCol, outRow, _ = tess_stars2px_function_entry(ids, ras, decs)
    df = pd.DataFrame(
        {
            "ra": ras[outID],
            "dec": decs[outID],
            "abs_b": abs_b[outID],
            "sector": outSec,
            "camera": outCam,
            "ccd": outCcd,
            "col": outCol,
            "row": outRow,
        }
    )
    m = (df["sector"] >= 1) & (df["sector"] <= 97) & (df["col"] >= 130) & (df["col"] <= 2000) & (df["row"] >= 90) & (df["row"] <= 1960)
    df = df[m].copy()
    df["cb"] = (df["col"] // 110).astype(int)
    df["rb"] = (df["row"] // 110).astype(int)
    df = df.drop_duplicates(subset=["sector", "camera", "ccd", "cb", "rb"]).drop(columns=["cb", "rb"])

    def _pick_stratified(sub: pd.DataFrame, n_want: int, lowb_frac: float, grid_n: int, tag: str, s_off: int) -> list[dict[str, Any]]:
        lb = sub[sub["abs_b"] < 15.0].sample(frac=1.0, random_state=seed + s_off)
        hb = sub[sub["abs_b"] >= 15.0].sample(frac=1.0, random_state=seed + s_off + 1)
        n_lb = min(len(lb), int(round(n_want * lowb_frac)))
        n_hb = min(len(hb), n_want - n_lb)
        part = pd.concat([lb.head(n_lb), hb.head(n_hb)], ignore_index=True).sample(frac=1.0, random_state=seed + s_off + 2)
        out = []
        for r in part.to_dict(orient="records"):
            r["grid_n"] = grid_n
            r["tag"] = tag
            out.append(r)
        return out

    # Prioritize fast 30-min C1-2 (75%) + 10-min C3-4 (25%) for C1-4 pool
    c12 = df[df["sector"] <= 26]
    c34 = df[(df["sector"] >= 27) & (df["sector"] <= 55)]
    c58 = df[(df["sector"] >= 56) & (df["sector"] <= 96)]
    s97 = df[df["sector"] == 97]

    p_c12 = _pick_stratified(c12, int(round(n_c14_stamps * 0.78)), 0.30, 5, "C12", 10)
    p_c34 = _pick_stratified(c34, int(round(n_c14_stamps * 0.22)), 0.30, 3, "C34", 20)
    p_c58 = _pick_stratified(c58, n_c58_stamps, 0.35, 1, "C58", 30)
    p_s97 = _pick_stratified(s97, n_s97_stamps, 0.25, 1, "S97", 40)

    # Interleave so every shard mixes C1-4 + C5-8 + S97 + low-|b| evenly!
    plan = p_c12 + p_c34 + p_c58 + p_s97
    rng_shuf = np.random.default_rng(seed + 99)
    rng_shuf.shuffle(plan)
    return plan


def quality_gate_and_extract(
    tile,
    seq_cfg: SequenceFeatureConfig,
    cube_cfg: CubeFeatureConfig,
) -> tuple[dict[str, Any] | None, dict[str, Any] | None, str]:
    """Enforce strict 5-gate quiet-sky quality filter & extract v0.6.0 24-ch + 10-feat tensors."""
    # Gate 2: Saturation / CCD bloom rejection
    med_img = np.nanmedian(tile.flux, axis=0)
    if not np.isfinite(med_img).any():
        return None, None, "rej_nonfinite_raw"
    if float(np.nanmax(med_img)) > 80000.0 or float(np.nanmedian(med_img)) < -500.0:
        return None, None, "rej_saturated"

    cl = prepare_difference_cube(tile, sign=1, apply_v5_cpm=True)
    if cl is None:
        return None, None, "rej_prep_fail"

    fs = extract_full_sector_sequence(tile, cfg=seq_cfg, sign=1, clean=cl)
    fc = extract_spatiotemporal_cube(tile, cfg=cube_cfg, sign=1, clean=cl)
    if fs is None or fc is None:
        return None, None, "rej_extract_fail"

    # Gate 3: Coverage completeness (>= 65% valid time bins -> no truncated partial sectors!)
    if int(np.sum(fs["mask"] > 0.5)) < 166 or int(np.sum(fc["mask"] > 0.5)) < 84:
        return None, None, "rej_short_sector"

    # Gate 4: Strict NaN/Inf integrity across all 24 1D channels & 10 Cube features
    if not (np.isfinite(fs["x"]).all() and np.isfinite(fc["tokens"]).all()):
        return None, None, "rej_nan_tensor"

    # Gate 5: Quiet-sky purity (exclude extreme eclipsing binaries / bright variables / real transients!)
    ok_1d = fs["mask"] > 0.5
    p995_1d = float(np.percentile(np.abs(fs["x"][ok_1d, 0]), 99.5))
    ok_3d = fc["mask"] > 0.5
    p995_3d = float(np.percentile(np.abs(fc["tokens"][ok_3d, :81, 0]), 99.5))
    if p995_1d >= 18.0 or p995_3d >= 20.0:
        return None, None, "rej_variable_outlier"

    fs["cube_id"] = tile.cube_id
    fc["cube_id"] = tile.cube_id
    return fs, fc, "ok"


def main() -> None:
    ap = argparse.ArgumentParser(description="Harvest 50k high-quality pure v0.6.0 cubes (-> 100k corpus).")
    ap.add_argument("--out-dir", type=Path, default=ROOT / "data" / "pretrain_shards_v060" / "corpus_50k")
    ap.add_argument("--target-cubes", type=int, default=50000, help="Stop once this many quality-gated v0.6.0 cubes are saved")
    ap.add_argument("--workers", type=int, default=12)
    ap.add_argument("--mast-rate", type=float, default=3.5)
    ap.add_argument("--shard-size", type=int, default=128)
    args = ap.parse_args()

    args.out_dir.mkdir(parents=True, exist_ok=True)
    excl = load_benchmark_exclusions()
    plan = sample_balanced_v060_plan()
    tag_counts = Counter(p["tag"] for p in plan)
    print(
        f"=== AstroLoop v0.6.0 Quality-Gated 50k Harvester ===\n"
        f"Target: {args.target_cubes:,} pure v0.6.0 cubes | Plan: {dict(tag_counts)} | excl={len(excl) if excl is not None else 0} | {format_memory_status()}",
        flush=True,
    )

    seq_cfg = SequenceFeatureConfig(n_channels=24)
    cube_cfg = CubeFeatureConfig(token_features=10)
    limiter = TokenBucketRateLimiter(rate_per_sec=args.mast_rate, burst=args.workers, name="mast_v060")

    def _process_pointing(idx_row: tuple[int, dict[str, Any]]) -> tuple[list[tuple[dict, dict]], Counter]:
        i, r = idx_row
        stats = Counter()
        limiter.acquire()
        gn = int(r["grid_n"])
        sec = int(r["sector"])
        sid = f"V060_{r['tag']}_S{sec:02d}_P{i:04d}"
        if gn == 1:
            if excl is not None and len(excl) > 0:
                pt = SkyCoord(float(r["ra"]), float(r["dec"]), unit="deg")
                if float(pt.separation(excl).deg.min()) < 0.08:
                    stats["rej_excl"] += 1
                    return [], stats
            c = fetch_tesscut_cube(float(r["ra"]), float(r["dec"]), sector=sec, cube_id=sid, size=17, retries=2)
            if c is None:
                stats["mast_empty"] += 1
                return [], stats
            c30 = standardize_cube_30m(c)
            tiles = [c30] if c30 is not None else []
        else:
            tiles = fetch_superstamp_tiles(
                ra=float(r["ra"]),
                dec=float(r["dec"]),
                sector=sec,
                stamp_id=sid,
                grid_n=gn,
                tile_size=17,
                exclude_coords=excl,
                exclude_deg=0.08,
                retries=2,
            )
            if not tiles:
                stats["mast_empty"] += 1
                return [], stats

        out_pairs = []
        for tile in tiles:
            try:
                fs, fc, status = quality_gate_and_extract(tile, seq_cfg, cube_cfg)
                stats[status] += 1
                if status == "ok" and fs is not None and fc is not None:
                    out_pairs.append((fs, fc))
            except Exception:
                stats["rej_exc"] += 1
        return out_pairs, stats

    existing = sorted(args.out_dir.glob("v060_seq_shard_*.npz"))
    shard_idx = int(existing[-1].stem.split("_")[-1]) + 1 if existing else 0
    total_cubes = shard_idx * args.shard_size
    seq_buf: list[dict[str, Any]] = []
    cube_buf: list[dict[str, Any]] = []
    q_totals = Counter()
    stamps_done = 0
    t0 = time.time()

    with concurrent.futures.ThreadPoolExecutor(max_workers=args.workers) as pool:
        in_flight: set[concurrent.futures.Future] = set()
        it = iter(enumerate(plan))
        max_if = args.workers + 2
        exhausted = False
        while True:
            while not exhausted and len(in_flight) < max_if and (total_cubes + len(seq_buf)) < args.target_cubes:
                try:
                    in_flight.add(pool.submit(_process_pointing, next(it)))
                except StopIteration:
                    exhausted = True
                    break
            if not in_flight:
                break
            done, in_flight = concurrent.futures.wait(in_flight, return_when=concurrent.futures.FIRST_COMPLETED)
            for fut in done:
                pairs, st = fut.result()
                q_totals.update(st)
                stamps_done += 1
                if stamps_done % 15 == 0 and len(seq_buf) < args.shard_size:
                    el = max(time.time() - t0, 1.0)
                    print(
                        f"  [Heartbeat] stamps={stamps_done} buf={len(seq_buf)}/{args.shard_size} "
                        f"saved={total_cubes:,} ({q_totals['ok']/el:.1f} cubes/s) empty={q_totals['mast_empty']} | {format_memory_status()}",
                        flush=True,
                    )
                for fs, fc in pairs:
                    seq_buf.append(fs)
                    cube_buf.append(fc)
                    if len(seq_buf) >= args.shard_size:
                        save_feature_shard(seq_buf, cube_buf, args.out_dir, shard_idx, prefix="v060_")
                        total_cubes += len(seq_buf)
                        elapsed = max(time.time() - t0, 1.0)
                        acc_n = q_totals["ok"]
                        tot_seen = sum(v for k, v in q_totals.items() if k != "mast_empty")
                        pass_pct = 100.0 * acc_n / max(tot_seen, 1)
                        print(
                            f"  [Shard {shard_idx:04d}] v060_cubes={total_cubes:,}/{args.target_cubes:,} ({acc_n/elapsed:.1f} cubes/s) "
                            f"| quality_pass={pass_pct:.1f}% (sat={q_totals['rej_saturated']}, short={q_totals['rej_short_sector']}, var={q_totals['rej_variable_outlier']}) "
                            f"| {format_memory_status()}",
                            flush=True,
                        )
                        shard_idx += 1
                        seq_buf.clear()
                        cube_buf.clear()
                        gc.collect()
                        check_memory_guard(min_avail_gb=10.0, hard_abort_gb=5.5, tag=f"harv_v060_{shard_idx}")
                        if total_cubes >= args.target_cubes:
                            exhausted = True
                            break

    if len(seq_buf) >= 16:
        save_feature_shard(seq_buf, cube_buf, args.out_dir, shard_idx, prefix="v060_")
        total_cubes += len(seq_buf)
    elapsed = max(time.time() - t0, 1.0)
    print(f"=== v0.6.0 50k Quality-Gated Harvest Complete: {total_cubes:,} cubes in {elapsed:.1f}s | stats={dict(q_totals)} ===", flush=True)


if __name__ == "__main__":
    main()
