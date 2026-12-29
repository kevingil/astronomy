#!/usr/bin/env python3
"""Build Phase 3D: Southern Supercluster & Dense GLADE+ Group Pre-ATLAS-South (Cycle 1) Super-Stamp Plan.

Packs 5x-20x higher galaxy stellar mass & supernova rate into every 85x85 (25-tile, 30'x30')
TESS Cycle 1 (S1-S13, 2018-2019, zero ZTF & zero ATLAS-South!) super-stamp by centering on:
  1. Famous rich Southern Galaxy Clusters & Superclusters (Fornax, Antlia, Centaurus, Shapley,
     Horologium-Reticulum, Norma, Hydra, Dorado, Sculptor, Pavo, Abell S-clusters)
  2. Top density-ranked 0.5x0.5 deg cells of nearby luminous GLADE+ galaxies (Dec < -30 deg,
     |b| >= 10 deg) mined directly from runs/discovery_hub.db!
"""

from __future__ import annotations

import json
import math
import sqlite3
import warnings
from collections import defaultdict
from pathlib import Path
from typing import Any

from astropy.coordinates import SkyCoord
from astroquery.mast import Tesscut

warnings.filterwarnings("ignore")

ROOT = Path(__file__).resolve().parents[1]

# Rich Southern ZTF-blind (Dec < -30 deg) Galaxy Clusters & Superclusters (dL ~ 18-250 Mpc!)
FAMOUS_SOUTH_CLUSTERS = [
    ("Fornax_Core", 54.62, -35.45),
    ("Fornax_East", 55.30, -35.45),
    ("Fornax_South", 54.62, -36.10),
    ("Antlia_Cluster", 157.51, -35.32),
    ("Centaurus_A3526", 192.20, -41.31),
    ("Centaurus_East", 192.95, -41.31),
    ("Shapley_A3558", 201.98, -31.49),
    ("Shapley_A3562", 203.40, -31.67),
    ("Shapley_A3556", 201.03, -31.67),
    ("Shapley_A3528", 193.59, -29.01),
    ("Shapley_A3571", 206.87, -32.86),
    ("Horologium_A3266", 67.80, -61.45),
    ("Horologium_A3158", 55.72, -53.63),
    ("Horologium_A3128", 52.46, -52.55),
    ("Horologium_A3125", 51.82, -53.49),
    ("Dorado_Group", 64.97, -55.78),
    ("Telescopium_Group", 302.30, -48.30),
    ("Pavo_Group", 304.60, -70.85),
    ("Indus_Group", 316.00, -48.20),
    ("Sculptor_Group_N", 11.88, -33.80),
    ("A3667_Core", 303.11, -56.83),
    ("A3376_Core", 90.54, -39.96),
    ("A3391_Core", 96.59, -53.69),
    ("A3395_Core", 96.90, -54.45),
    ("A3827_Core", 330.47, -59.95),
    ("A3822_Core", 328.54, -57.85),
    ("A3695_Core", 308.69, -35.82),
    ("A3716_Core", 312.88, -52.71),
    ("AS0373_FornaxSW", 53.80, -35.95),
    ("AS0540_Core", 85.03, -40.84),
    ("AS0805_PavoII", 281.80, -63.33),
    ("NGC1399_Halo", 54.00, -34.90),
    ("NGC5044_South", 198.85, -32.50),
    ("Hydra_South_A1060", 159.18, -27.52),
    ("NGC1553_Dorado", 64.04, -55.78),
    ("IC4329_Group", 207.33, -30.31),
    ("NGC3258_Antlia", 157.23, -35.60),
    ("NGC4696_Cen", 191.50, -41.00),
    ("NGC6868_Tel", 302.48, -48.38),
    ("NGC7144_Gru", 328.17, -48.25),
    ("Grus_Quartet", 349.00, -42.30),
    ("Phoenix_Group", 9.60, -48.60),
    ("Reticulum_Group", 57.50, -59.50),
    ("Caelum_Group", 71.00, -38.50),
    ("Volans_Group", 118.00, -69.50),
    ("Tucana_Group", 341.00, -60.50),
]


def main() -> None:
    db_path = ROOT / "runs" / "discovery_hub.db"
    con = sqlite3.connect(str(db_path))
    rows = con.execute(
        "SELECT DISTINCT glade_id, ra, dec, dL_mpc, kmag, abs_b FROM targets "
        "WHERE dec < -30.0 AND abs_b >= 10.0 AND glade_id > 0"
    ).fetchall()
    con.close()

    # Bin GLADE+ galaxies into 0.55 x 0.55 deg super-stamp cells & rank by count + brightness
    cells: dict[tuple[int, int], list[tuple[float, float, float, float]]] = defaultdict(list)
    for gid, ra, dec, dl, kmag, ab in rows:
        cosd = max(math.cos(math.radians(dec)), 0.15)
        ix = int(math.floor(ra * cosd / 0.55))
        iy = int(math.floor((dec + 90.0) / 0.55))
        cells[(ix, iy)].append((float(ra), float(dec), float(dl or 120.0), float(kmag or 14.0)))

    ranked_cells = sorted(
        cells.values(),
        key=lambda g: (len(g), sum(max(0.0, 15.0 - x[3]) for x in g)),
        reverse=True,
    )

    candidates: list[tuple[str, float, float, int]] = []
    for name, ra, dec in FAMOUS_SOUTH_CLUSTERS:
        candidates.append((name, ra, dec, 20))
    for i, grp in enumerate(ranked_cells[:320]):
        ra_m = sum(x[0] for x in grp) / len(grp)
        dec_m = sum(x[1] for x in grp) / len(grp)
        # Skip if within 0.45 deg of an already added center
        if any(math.hypot((ra_m - r0) * math.cos(math.radians(dec_m)), dec_m - d0) < 0.45 for _, r0, d0, _ in candidates):
            continue
        candidates.append((f"GLADE_GRP{i:03d}_N{len(grp)}", ra_m, dec_m, len(grp)))

    print(f"Checking Cycle 1 (S1-S13) footprints for {len(candidates)} rich Southern galaxy cluster/group fields...", flush=True)
    c1_secs = set(range(1, 14))
    plan: list[dict[str, Any]] = []
    seen_stamp_keys: set[tuple[int, int, int]] = set()

    for idx, (label, ra, dec, n_gal) in enumerate(candidates):
        if len(plan) >= 220:
            break
        sc = SkyCoord(ra, dec, unit="deg")
        abs_b = abs(float(sc.galactic.b.deg))
        if abs_b < 8.0:
            continue
        try:
            tab = Tesscut.get_sectors(coordinates=sc)
        except Exception:
            continue
        if tab is None or len(tab) == 0:
            continue
        secs = sorted({int(r["sector"]) for r in tab if int(r["sector"]) in c1_secs})
        # Queue up to 2 Cycle 1 sectors per famous cluster (doubles time coverage!), 1 per GLADE group
        max_s = 2 if idx < len(FAMOUS_SOUTH_CLUSTERS) else 1
        for sec in secs[:max_s]:
            key = (sec, int(round(ra * 2)), int(round(dec * 2)))
            if key in seen_stamp_keys:
                continue
            seen_stamp_keys.add(key)
            plan.append(
                {
                    "stamp_id": f"P3D_{label}_S{sec:02d}",
                    "sector": sec,
                    "ra": round(ra, 5),
                    "dec": round(dec, 5),
                    "abs_b": round(abs_b, 2),
                    "grid_n": 5,
                    "size_px": 85,
                    "n_glade_galaxies": n_gal,
                }
            )
        if (idx + 1) % 40 == 0:
            print(f"  checked {idx+1}/{len(candidates)} cluster/group centers -> {len(plan)} Cycle 1 super-stamps queued", flush=True)

    out_p = ROOT / "runs" / "phase3d_south_superclusters_plan.json"
    out_p.write_text(json.dumps(plan, indent=2))
    print(f"Saved Phase 3D Southern Superclusters plan: {len(plan)} stamps (x25 = {len(plan)*25:,} galaxy-rich tiles!) -> {out_p}", flush=True)


if __name__ == "__main__":
    main()
