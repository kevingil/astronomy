#!/usr/bin/env python3
"""Build Phase 4B: Galaxy-Packed Pre-ATLAS-South Cycle 1 (S1-S13) Untargeted Super-Stamp Plan.

100% offline using local `runs/discovery_hub.db` (18,500+ Southern Dec < -30° galaxies)
+ `tess_stars2px` exact TESS camera/CCD visibility!
Packs 300 non-overlapping 85x85 (30'x30', 25 tiles/stamp = 7,500 tiles) stamps onto the
highest-density Southern galaxy groups/clusters NOT yet covered by Phases 3B, 3D, or 4A.
"""

from __future__ import annotations

import json
import math
import sqlite3
from collections import defaultdict
from pathlib import Path

import numpy as np
from tess_stars2px import tess_stars2px_function_entry

ROOT = Path(__file__).resolve().parents[1]


def main() -> None:
    db = ROOT / "runs" / "discovery_hub.db"
    con = sqlite3.connect(str(db), timeout=30.0)
    rows = con.execute(
        "SELECT DISTINCT ROUND(ra, 4), ROUND(dec, 4) FROM targets WHERE dec < -30.0 AND tier != 'phase3_untargeted'"
    ).fetchall()
    con.close()
    print(f"Loaded {len(rows):,} unique Southern (Dec < -30°) galaxies from discovery_hub.db", flush=True)

    # Bin galaxies onto a ~0.50 deg sky grid (exact 85x85 TESS super-stamp footprint!)
    bins: dict[tuple[int, int], list[tuple[float, float]]] = defaultdict(list)
    for ra, dec in rows:
        b_dec = int(math.floor((dec + 90.0) / 0.50))
        step_ra = 0.50 / max(math.cos(math.radians(dec)), 0.15)
        b_ra = int(math.floor((ra % 360.0) / step_ra))
        bins[(b_dec, b_ra)].append((float(ra), float(dec)))

    # Rank bins by galaxy count (preferrich galaxy groups/clusters, |b| > 10° where possible!)
    candidates = []
    for _, pts in bins.items():
        ra_c = float(np.mean([p[0] for p in pts]))
        dec_c = float(np.mean([p[1] for p in pts]))
        # Rough Galactic latitude check to avoid dense Galactic plane crowding
        # Galactic North Pole: RA=192.8595, Dec=+27.1284
        ra_r, dec_r = math.radians(ra_c), math.radians(dec_c)
        ra_g, dec_g = math.radians(192.8595), math.radians(27.1284)
        sin_b = math.sin(dec_r) * math.sin(dec_g) + math.cos(dec_r) * math.cos(dec_g) * math.cos(ra_r - ra_g)
        gal_b = math.degrees(math.asin(max(-1.0, min(1.0, sin_b))))
        if abs(gal_b) < 12.0:
            continue
        candidates.append((len(pts), ra_c, dec_c, round(gal_b, 1)))

    candidates.sort(key=lambda x: x[0], reverse=True)
    print(f"Non-Galactic-plane (|b|>=12°) Southern 0.5° cells: {len(candidates):,} (top cell has {candidates[0][0]} galaxies!)", flush=True)

    # Load all already-scanned/planned Cycle 1 stamps (Phases 3B, 3D, 4A) to ensure zero overlap!
    prev: list[dict] = []
    for fn in (
        "runs/phase3b_cycle1_south_plan.json",
        "runs/phase3d_south_superclusters_plan.json",
        "runs/phase4a_cycle1_v070_plan.json",
    ):
        p = ROOT / fn
        if p.exists():
            prev.extend(json.loads(p.read_text()))
    print(f"Excluding overlap (<0.52°) with {len(prev):,} existing Cycle 1 stamps", flush=True)

    # Query tess_stars2px offline in one vectorized call for top 2,500 richest cells!
    top = candidates[:2500]
    tids = np.arange(len(top), dtype=np.int64)
    ras = np.array([c[1] for c in top], dtype=np.float64)
    decs = np.array([c[2] for c in top], dtype=np.float64)
    out_id, _, _, out_sec, _, _, out_col, out_row, _ = tess_stars2px_function_entry(tids, ras, decs)

    # Map each cell -> valid Cycle 1 sectors (S1-S13) with safe CCD margin (>= 60 px from CCD edge!)
    cell_c1_secs: dict[int, list[int]] = defaultdict(list)
    for idx, sec, col, row in zip(out_id, out_sec, out_col, out_row):
        sec_i = int(sec)
        if 1 <= sec_i <= 13 and 80 <= col <= 2010 and 80 <= row <= 1980:
            cell_c1_secs[int(idx)].append(sec_i)

    plan: list[dict] = []
    chosen_by_sec: dict[int, list[tuple[float, float]]] = defaultdict(list)
    for x in prev:
        chosen_by_sec[int(x["sector"])].append((float(x["ra"]), float(x["dec"])))

    per_sec_cap = 35
    per_sec_cnt: dict[int, int] = defaultdict(int)
    target_total = 300

    for idx, (n_gal, ra_c, dec_c, gal_b) in enumerate(top):
        secs = cell_c1_secs.get(idx, [])
        if not secs:
            continue
        # Pick the Cycle 1 sector with fewest stamps so far to keep sky coverage balanced
        secs.sort(key=lambda s: per_sec_cnt[s])
        for sec in secs:
            if per_sec_cnt[sec] >= per_sec_cap:
                continue
            # Check non-overlap within 0.52 deg in this sector
            cosd = math.cos(math.radians(dec_c))
            if any(math.hypot((ra_c - rx) * cosd, dec_c - dx) < 0.52 for rx, dx in chosen_by_sec[sec]):
                continue
            per_sec_cnt[sec] += 1
            chosen_by_sec[sec].append((ra_c, dec_c))
            plan.append(
                {
                    "stamp_id": f"P4B_S{sec:02d}_G{per_sec_cnt[sec]:03d}_n{n_gal}",
                    "ra": round(ra_c, 5),
                    "dec": round(dec_c, 5),
                    "sector": sec,
                    "grid_n": 5,
                    "size_px": 85,
                    "n_galaxies_in_stamp": n_gal,
                    "gal_b_deg": gal_b,
                    "abs_b": round(abs(gal_b), 1),
                }
            )
            break
        if len(plan) >= target_total:
            break

    out_p = ROOT / "runs" / "phase4b_cycle1_rich_groups_plan.json"
    out_p.write_text(json.dumps(plan, indent=2))
    tot_gal = sum(p["n_galaxies_in_stamp"] for p in plan)
    sec_dist = dict(sorted(per_sec_cnt.items()))
    print(
        f"Saved Phase 4B Galaxy-Packed Cycle 1 plan: {len(plan)} stamps (x25 = {len(plan)*25:,} new tiles!) "
        f"covering {tot_gal:,} known Southern galaxies (mean {tot_gal/max(len(plan),1):.1f} gal/stamp!) -> {out_p}",
        flush=True,
    )
    print(f"Per-sector distribution: {sec_dist}", flush=True)


if __name__ == "__main__":
    main()
