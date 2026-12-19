#!/usr/bin/env python3
"""High-throughput, leakage-free TESS corpus & Benchmark v2 ingestion CLI.

Examples:
  # 1. Build Scaled Benchmark v2 (up to 200 real TESS SNe + 250 quiet GLADE+ galaxies)
  .venv/bin/python scripts/ingest_tess_corpus.py --mode benchmark --max-sne 200 --max-galaxies 250

  # 2. Build Large-Scale Pretraining Corpus (~12,000+ real TESS cubes via 250 7x7 super-stamps)
  #    Automatically excludes all Benchmark v2 coordinates within 0.08 deg!
  .venv/bin/python scripts/ingest_tess_corpus.py --mode pretrain --n-superstamps 250 --workers 8
"""

from __future__ import annotations

import argparse
import concurrent.futures
import json
import sys
import time
from pathlib import Path

import numpy as np
from astropy.coordinates import SkyCoord
from astroquery.mast import Tesscut
from tess_stars2px import tess_stars2px_function_entry

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from snkn.data.tess_ingest import (
    fetch_tesscut_cube,
    ingest_superstamp_corpus,
    query_fausnaugh_sne_catalog,
    query_glade_allsky,
)


def _approx_sector_ranges() -> dict[int, tuple[float, float]]:
    return {s: (1325.0 + (s - 1) * 27.35, 1325.0 + s * 27.35) for s in range(1, 95)}


def build_benchmark_v2(out_dir: Path, max_sne: int = 200, max_galaxies: int = 250, workers: int = 8) -> None:
    cube_dir = out_dir / "cubes"
    cube_dir.mkdir(parents=True, exist_ok=True)
    sec_ranges = _approx_sector_ranges()

    print(f"1/2 Querying full Fausnaugh+2023 real TESS SN catalog (target <= {max_sne})...", flush=True)
    df_sn = query_fausnaugh_sne_catalog()
    print(f"    Catalog rows with valid TmagP & tPeak: {len(df_sn)}", flush=True)

    # Map all Fausnaugh+2023 SNe to TESS sectors OFFLINE via tess-point (100x faster than MAST get_sectors!)
    sn_ids = np.arange(len(df_sn), dtype=np.int64)
    outID, _, _, outSec, _, _, outCol, outRow, _ = tess_stars2px_function_entry(
        sn_ids, df_sn["_RA"].to_numpy(dtype=np.float64), df_sn["_DE"].to_numpy(dtype=np.float64)
    )
    sn_to_sectors: dict[int, list[int]] = {}
    for oid, sec, col, row in zip(outID, outSec, outCol, outRow):
        if 1 <= sec <= 58 and 55 <= col <= 2080 and 12 <= row <= 2036:
            sn_to_sectors.setdefault(int(oid), []).append(int(sec))

    sn_tasks = []
    for idx, row in df_sn.iterrows():
        secs = sn_to_sectors.get(int(idx), [])
        if not secs:
            continue
        tpeak = float(row["tPeak_btjd"])
        best_s, best_d = None, 9999.0
        for s in secs:
            t0, t1 = sec_ranges.get(s, (0.0, 0.0))
            d = abs(tpeak - 0.5 * (t0 + t1))
            if d < best_d:
                best_d, best_s = d, s
        if best_s is not None and best_d <= 24.0:
            sn_tasks.append((row, best_s))
    print(f"    Offline tess-point matched {len(sn_tasks)} real TESS SNe with sector overlap!", flush=True)

    def _fetch_sn(task):
        row, best_s = task
        name = str(row["Name"]).strip().replace(" ", "")
        ra, dec = float(row["_RA"]), float(row["_DE"])
        tmag, tpeak = float(row["TmagP"]), float(row["tPeak_btjd"])
        cube_id = f"REALSN_{name}_S{best_s:02d}"
        cube = fetch_tesscut_cube(
            ra=ra,
            dec=dec,
            sector=best_s,
            cube_id=cube_id,
            size=17,
            cache_dir=cube_dir,
            meta={"kind": "real_sn", "sn_name": name, "tmag_peak": tmag, "tpeak_btjd": tpeak},
        )
        if cube is None:
            return None
        tmin, tmax = float(np.nanmin(cube.time)), float(np.nanmax(cube.time))
        if not (tmin - 5.0 <= tpeak <= tmax + 10.0):
            return None
        return {
            "cube_id": cube_id,
            "sn_name": name,
            "ra": ra,
            "dec": dec,
            "sector": best_s,
            "tmag_peak": tmag,
            "tpeak_btjd": tpeak,
        }

    sn_records = []
    with concurrent.futures.ThreadPoolExecutor(max_workers=workers) as ex:
        for res in ex.map(_fetch_sn, sn_tasks):
            if res is not None:
                sn_records.append(res)
                if len(sn_records) % 10 == 0 or len(sn_records) <= 5:
                    print(f"    [SN {len(sn_records)}/{max_sne}] {res['cube_id']} Tmag={res['tmag_peak']:.2f}", flush=True)
                if len(sn_records) >= max_sne:
                    break

    print(f"2/2 Querying all-sky GLADE+ quiet galaxies (target <= {max_galaxies})...", flush=True)
    df_gal = query_glade_allsky(max_galaxies=12000)
    # Map offline via tess-point across Cycles 1-8
    ids = np.arange(len(df_gal), dtype=np.int64)
    outID, _, _, outSec, outCam, outCcd, outCol, outRow, _ = tess_stars2px_function_entry(
        ids, df_gal["RAJ2000"].to_numpy(), df_gal["DEJ2000"].to_numpy()
    )
    ok = (outSec >= 1) & (outSec <= 85) & (outCol >= 65) & (outCol <= 2070) & (outRow >= 20) & (outRow <= 2028)
    hits = df_gal.iloc[outID[ok]].copy().reset_index(drop=True)
    hits["sector"] = outSec[ok]
    hits = hits.sample(frac=1.0, random_state=2026).drop_duplicates(subset=["GLADE+"]).head(max_galaxies * 3)

    # Exclude galaxies near real SNe
    sn_sc = SkyCoord([r["ra"] for r in sn_records], [r["dec"] for r in sn_records], unit="deg") if sn_records else None

    def _fetch_gal(row):
        gid = int(row["GLADE+"])
        ra, dec = float(row["RAJ2000"]), float(row["DEJ2000"])
        if sn_sc is not None and len(sn_sc) > 0:
            if float(np.min(SkyCoord(ra, dec, unit="deg").separation(sn_sc).deg)) < 0.08:
                return None
        sec = int(row["sector"])
        cube_id = f"QUIET_G{gid}_S{sec:02d}"
        cube = fetch_tesscut_cube(
            ra=ra,
            dec=dec,
            sector=sec,
            cube_id=cube_id,
            size=17,
            cache_dir=cube_dir,
            meta={"kind": "quiet_galaxy", "glade_id": gid, "dL_mpc": float(row["dL"])},
        )
        if cube is None or len(cube.time) < 40:
            return None
        med_c = float(np.nanmedian(cube.flux[:, 8, 8]))
        if not np.isfinite(med_c) or med_c > 5e4:
            return None
        return {"cube_id": cube_id, "glade_id": gid, "ra": ra, "dec": dec, "sector": sec, "dL_mpc": float(row["dL"])}

    gal_records = []
    with concurrent.futures.ThreadPoolExecutor(max_workers=workers) as ex:
        for res in ex.map(_fetch_gal, [row for _, row in hits.iterrows()]):
            if res is not None:
                gal_records.append(res)
                if len(gal_records) % 20 == 0 or len(gal_records) <= 5:
                    print(f"    [GAL {len(gal_records)}/{max_galaxies}] {res['cube_id']} dL={res['dL_mpc']:.1f}Mpc", flush=True)
                if len(gal_records) >= max_galaxies:
                    break

    manifest = {
        "created_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
        "real_sne": sn_records,
        "quiet_galaxies": gal_records,
    }
    mpath = out_dir / "benchmark_v2_manifest.json"
    mpath.write_text(json.dumps(manifest, indent=2))
    print(f"Saved Benchmark v2 manifest ({len(sn_records)} real SNe, {len(gal_records)} quiet galaxies) -> {mpath}")


def main() -> None:
    ap = argparse.ArgumentParser(description="High-throughput TESS corpus & Benchmark v2 ingestion.")
    ap.add_argument("--mode", choices=["benchmark", "pretrain", "all"], required=True)
    ap.add_argument("--data-dir", type=Path, default=ROOT / "data")
    ap.add_argument("--shard-dir", type=Path, default=None, help="Output shard dir (defaults to data/pretrain_shards_v51/superstamps)")
    ap.add_argument("--max-sne", type=int, default=200)
    ap.add_argument("--max-galaxies", type=int, default=250)
    ap.add_argument("--target-tiles", type=int, default=46000, help="Target number of real 17x17 TESS cubes in pretraining corpus")
    ap.add_argument("--n-superstamps", type=int, default=2600, help="Max super-stamp candidates (auto-oversampled to hit target-tiles)")
    ap.add_argument("--grid-n", type=int, default=5)
    ap.add_argument("--shard-size", type=int, default=512)
    ap.add_argument("--workers", type=int, default=10)
    ap.add_argument("--seed", type=int, default=2026)
    args = ap.parse_args()

    bench_dir = args.data_dir / "benchmark_v2"
    shard_dir = args.shard_dir or (args.data_dir / "pretrain_shards_v51" / "superstamps")

    if args.mode in ("benchmark", "all"):
        build_benchmark_v2(bench_dir, max_sne=args.max_sne, max_galaxies=args.max_galaxies, workers=args.workers)

    if args.mode in ("pretrain", "all"):
        excl_coords = None
        mpath = bench_dir / "benchmark_v2_manifest.json"
        if mpath.exists():
            m = json.loads(mpath.read_text())
            ras = [r["ra"] for r in m.get("real_sne", [])] + [r["ra"] for r in m.get("quiet_galaxies", [])]
            decs = [r["dec"] for r in m.get("real_sne", [])] + [r["dec"] for r in m.get("quiet_galaxies", [])]
            if ras:
                excl_coords = SkyCoord(ras, decs, unit="deg")
                print(f"Enforcing 0.08 deg exclusion cone around {len(ras)} Benchmark v2 coordinates.", flush=True)
        res = ingest_superstamp_corpus(
            out_dir=shard_dir,
            n_superstamps=args.n_superstamps,
            target_tiles=args.target_tiles,
            grid_n=args.grid_n,
            shard_size=args.shard_size,
            max_workers=args.workers,
            exclude_coords=excl_coords,
            seed=args.seed,
        )
        print("Pretraining ingestion complete:", json.dumps(res, indent=2))


if __name__ == "__main__":
    main()
