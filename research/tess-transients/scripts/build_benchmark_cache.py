#!/usr/bin/env python3
"""Download and cache real TESS cutouts for the frozen benchmark suite.

Downloads:
1. ~30 real known TESS supernovae from Fausnaugh et al. (2023, J/ApJ/956/108)
   spanning TmagP ~ 15.5 to 19.5 where tPeak falls inside an observed TESS sector.
2. ~45 real quiet GLADE+ nearby galaxies (dL <= 120 Mpc) across diverse TESS sectors
   (including southern sky, clean and noisy sectors, and multi-sector pairs) to serve
   as real pixel canvases for PSF-injected KNe/SNe and empirical null controls.
"""

from __future__ import annotations

import concurrent.futures
import json
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd
from astroquery.mast import Tesscut
from astroquery.vizier import Vizier
from astropy.coordinates import SkyCoord

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from tesshunt.data import fetch_tesscut_cube

CACHE_DIR = ROOT / "cache" / "benchmark_cubes"
META_DIR = ROOT / "benchmark"


def get_sector_time_ranges() -> dict[int, tuple[float, float]]:
    """Return approximate BTJD [start, end] for TESS sectors 1-75 (for matching tPeak)."""
    # Sector 1 started BTJD 1325.3 (2018-07-25); each sector ~27.4 days
    # We'll verify exact time range after fetching the cutout!
    return {s: (1325.0 + (s - 1) * 27.35, 1325.0 + s * 27.35) for s in range(1, 90)}


def fetch_real_tess_sne(target_count: int = 28) -> list[dict]:
    """Query Fausnaugh et al. (2023) J/ApJ/956/108 on VizieR CfA and cache real SN cubes."""
    print("Querying Fausnaugh+2023 (J/ApJ/956/108) via VizieR CfA...")
    v = Vizier(vizier_server="vizier.cfa.harvard.edu", columns=["**"], row_limit=500, timeout=30)
    tab = v.get_catalogs("J/ApJ/956/108")[0]
    df = tab.to_pandas()

    # Keep rows with valid RA, Dec, TmagP, tPeak
    df = df.dropna(subset=["_RA", "_DE", "TmagP", "tPeak"]).copy()
    df["TmagP"] = pd.to_numeric(df["TmagP"], errors="coerce")
    df["tPeak"] = pd.to_numeric(df["tPeak"], errors="coerce")
    df = df.dropna(subset=["TmagP", "tPeak"])

    # Convert BJD to BTJD if needed (TESS BTJD = BJD - 2457000)
    df["tPeak_btjd"] = np.where(df["tPeak"] > 2400000, df["tPeak"] - 2457000.0, df["tPeak"])

    # Stratify across magnitude bins so we test bright (15.5-17.5), mid (17.5-18.5), faint (18.5-20.0)
    bins = [
        (15.5, 17.2, 8),
        (17.2, 18.2, 10),
        (18.2, 19.2, 10),
        (19.2, 20.5, 8),
    ]
    selected = []
    rng = np.random.default_rng(42)
    for lo, hi, n_want in bins:
        sub = df[(df["TmagP"] >= lo) & (df["TmagP"] < hi)]
        if len(sub) == 0:
            continue
        # Prefer Qual == 1 or high Np if present
        sub = sub.sample(frac=1.0, random_state=42)
        selected.append(sub.head(n_want * 2))
    cand_df = pd.concat(selected, ignore_index=True)

    sec_approx = get_sector_time_ranges()
    records = []

    def _process_sn(row):
        name = str(row["Name"]).strip().replace(" ", "")
        ra = float(row["_RA"])
        dec = float(row["_DE"])
        tmag = float(row["TmagP"])
        tpeak = float(row["tPeak_btjd"])
        # Query sectors for this coordinate
        try:
            sec_tab = Tesscut.get_sectors(coordinates=SkyCoord(ra, dec, unit="deg"))
        except Exception:
            return None
        if sec_tab is None or len(sec_tab) == 0:
            return None

        # Pick sector whose approximate window is closest to tPeak (within 20 days)
        best_sec = None
        best_dist = 9999.0
        for s_row in sec_tab:
            s = int(s_row["sector"])
            if s > 55:
                continue  # Fausnaugh+2023 covers first 4 years (Sectors 1-55)
            t0, t1 = sec_approx.get(s, (0, 0))
            mid = 0.5 * (t0 + t1)
            d = abs(tpeak - mid)
            if d < best_dist:
                best_dist = d
                best_sec = s
        if best_sec is None or best_dist > 25.0:
            return None

        cube_id = f"REALSN_{name}_S{best_sec:02d}"
        try:
            cube = fetch_tesscut_cube(
                ra=ra,
                dec=dec,
                sector=best_sec,
                cube_id=cube_id,
                size=17,
                cache_dir=CACHE_DIR,
                meta={
                    "kind": "real_sn",
                    "sn_name": name,
                    "tmag_peak": tmag,
                    "tpeak_btjd": tpeak,
                    "z": float(row["z"]) if pd.notna(row.get("z")) else np.nan,
                },
            )
        except Exception:
            return None
        if cube is None:
            return None

        # Verify tPeak or significant rise actually overlaps this sector!
        tmin, tmax = float(np.nanmin(cube.time)), float(np.nanmax(cube.time))
        # SN should rise or peak inside [tmin + 1.5, tmax + 10.0] (so rise is visible in sector)
        if not (tmin + 1.0 <= tpeak <= tmax + 8.0):
            return None

        # Check target is well inside stamp
        tx, ty = cube.target_xy
        if not (4.0 <= tx <= 12.0 and 4.0 <= ty <= 12.0):
            return None

        return {
            "cube_id": cube_id,
            "kind": "real_sn",
            "sn_name": name,
            "ra": ra,
            "dec": dec,
            "sector": best_sec,
            "tmag_peak": tmag,
            "tpeak_btjd": tpeak,
            "t_min": tmin,
            "t_max": tmax,
            "cadence_sec": cube.cadence_sec,
        }

    with concurrent.futures.ThreadPoolExecutor(max_workers=6) as ex:
        for res in ex.map(_process_sn, [row for _, row in cand_df.iterrows()]):
            if res is not None:
                records.append(res)
                print(
                    f"  [SN {len(records)}/{target_count}] {res['cube_id']} "
                    f"Tmag={res['tmag_peak']:.2f} tPeak={res['tpeak_btjd']:.1f} "
                    f"window=[{res['t_min']:.1f}, {res['t_max']:.1f}]"
                )
                if len(records) >= target_count:
                    break
    return records


def fetch_quiet_glade_galaxies(target_count: int = 44) -> list[dict]:
    """Query nearby GLADE+ galaxies (dL <= 120 Mpc) and cache quiet TESS cutouts."""
    print("Querying GLADE+ (VII/291/gladep) via VizieR CfA for quiet galaxy canvases...")
    v = Vizier(
        vizier_server="vizier.cfa.harvard.edu",
        columns=["GLADE+", "HyperLEDA", "RAJ2000", "DEJ2000", "dL", "M*", "Kmag", "Bmag"],
        row_limit=1200,
        timeout=30,
    )
    # Grab nearby bright/massive galaxies (dL between 15 and 120 Mpc, Bmag < 15.5)
    tabs = v.query_constraints(catalog="VII/291/gladep", dL="15..120", Bmag="<15.5")
    df = tabs[0].to_pandas()
    df = df.dropna(subset=["RAJ2000", "DEJ2000", "dL"]).copy()
    # Keep well away from Galactic plane |b| > 15 roughly by sampling diverse RA/Dec
    # Use astropy galactic latitude filter
    coords = SkyCoord(df["RAJ2000"].values, df["DEJ2000"].values, unit="deg")
    df["gal_b"] = coords.galactic.b.deg
    df = df[df["gal_b"].abs() > 20.0].copy()
    # Sample evenly across southern and northern sky
    south = df[df["DEJ2000"] < -25.0].sample(frac=1.0, random_state=101).head(60)
    north = df[df["DEJ2000"] >= -25.0].sample(frac=1.0, random_state=102).head(40)
    cand_df = pd.concat([south, north], ignore_index=True).sample(frac=1.0, random_state=103)

    records = []

    def _process_gal(row):
        gid = str(row["GLADE+"]).strip()
        ra = float(row["RAJ2000"])
        dec = float(row["DEJ2000"])
        dl = float(row["dL"])
        mstar = float(row["M*"]) if pd.notna(row.get("M*")) else np.nan
        try:
            sec_tab = Tesscut.get_sectors(coordinates=SkyCoord(ra, dec, unit="deg"))
        except Exception:
            return None
        if sec_tab is None or len(sec_tab) == 0:
            return None
        # Prefer sectors from Prime (1-26, 30m), EM1 (27-55, 10m), and EM2 (56-75, 200s -> bin or keep)
        # Keep Sectors 1-55 for benchmark speed/uniformity (30m & 10m), plus a few >55
        secs = [int(s["sector"]) for s in sec_tab if int(s["sector"]) <= 68]
        if not secs:
            return None
        # Pick one primary sector (and if available, record an alternate sector for cross-sector ref testing!)
        s_primary = secs[0]
        s_alt = secs[1] if len(secs) >= 2 else None
        cube_id = f"GAL_G{gid}_S{s_primary:02d}"
        try:
            cube = fetch_tesscut_cube(
                ra=ra,
                dec=dec,
                sector=s_primary,
                cube_id=cube_id,
                size=17,
                cache_dir=CACHE_DIR,
                meta={
                    "kind": "quiet_galaxy",
                    "glade_id": gid,
                    "dL_mpc": dl,
                    "mstar_1e10": mstar,
                    "alt_sector": s_alt,
                },
            )
        except Exception:
            return None
        if cube is None:
            return None

        tx, ty = cube.target_xy
        if not (4.0 <= tx <= 12.0 and 4.0 <= ty <= 12.0):
            return None

        # Reject severely saturated stamps (>1e5 e-/s at target)
        good = cube.quality == 0
        if np.sum(good) < 200:
            return None
        med_center = float(np.nanmedian(cube.flux[good, int(round(ty)), int(round(tx))]))
        if not np.isfinite(med_center) or med_center > 5e4:
            return None

        return {
            "cube_id": cube_id,
            "kind": "quiet_galaxy",
            "glade_id": gid,
            "ra": ra,
            "dec": dec,
            "sector": s_primary,
            "alt_sector": s_alt,
            "dL_mpc": dl,
            "mstar_1e10": mstar,
            "cadence_sec": cube.cadence_sec,
            "n_frames": len(cube.time),
            "med_center_flux": med_center,
        }

    with concurrent.futures.ThreadPoolExecutor(max_workers=6) as ex:
        for res in ex.map(_process_gal, [row for _, row in cand_df.iterrows()]):
            if res is not None:
                records.append(res)
                print(
                    f"  [GAL {len(records)}/{target_count}] {res['cube_id']} "
                    f"dL={res['dL_mpc']:.1f}Mpc cad={res['cadence_sec']:.0f}s "
                    f"N={res['n_frames']} altS={res['alt_sector']}"
                )
                if len(records) >= target_count:
                    break
    return records


def main():
    t0 = time.time()
    META_DIR.mkdir(parents=True, exist_ok=True)
    sn_recs = fetch_real_tess_sne(target_count=26)
    gal_recs = fetch_quiet_glade_galaxies(target_count=44)

    manifest = {
        "created_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
        "real_sne": sn_recs,
        "quiet_galaxies": gal_recs,
    }
    out_path = META_DIR / "raw_manifest.json"
    out_path.write_text(json.dumps(manifest, indent=2))
    print(
        f"\nDone in {time.time() - t0:.1f}s! Cached {len(sn_recs)} real TESS SNe "
        f"and {len(gal_recs)} quiet GLADE+ galaxies -> {out_path}"
    )


if __name__ == "__main__":
    main()
