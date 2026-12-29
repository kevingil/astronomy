#!/usr/bin/env python3
"""Build & register all 4 parallel TESS discovery tiers into `runs/discovery_hub.db`.

Tiers (in strict deduplication priority order):
  1. tier1_gw_o4          : LIGO/Virgo/KAGRA O4 NS-bearing (BNS/NSBH/MassGap) GW skymap x GLADE+ x TESS!
  2. tier2_south_ztfblind : Southern ZTF-blind sky (Dec < -30 deg, 10-120 Mpc, full 3D off-nuclear!)
  3. tier3_deep_100_200mpc: Deep cosmic volume shell (100-200 Mpc, Cycles 5-8, 8x volume!)
  4. tier4_dusty_lowb     : Low Galactic latitude (5 <= |b| < 15 deg, TESS red-optical cuts dust!)

Enforces:
  - Strict 0.08 deg Benchmark v2 exclusion
  - <15" per-sector spatial deduplication across all 4 tiers
  - Idempotent upsert into SQLite WAL DiscoveryHub (`runs/discovery_hub.db`)
"""

from __future__ import annotations

import argparse
import concurrent.futures
import gzip
import io
import json
import math
import sys
import urllib.parse
import urllib.request
import warnings
from pathlib import Path
from typing import Any

import astropy.units as u
import numpy as np
import pandas as pd
from astropy.coordinates import SkyCoord
from astropy.io import fits
from astropy.time import Time
from astropy_healpix import HEALPix
from astroquery.vizier import Vizier
from tess_stars2px import TESS_Spacecraft_Pointing_Data, tess_stars2px_function_entry

warnings.filterwarnings("ignore")

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from snkn.hub import DiscoveryHub

# Known TESS Cycle 5-8 sector start BTJD anchor: Sector 65 began 2023-05-04 (BTJD ~ 3068.5), avg 27.35 d/sector
TESS_S65_BTJD = 3068.5
TESS_SEC_LEN_DAYS = 27.35
O4_START_GPS = 1368921618.0  # 2023-05-24 00:00 UTC
O4_END_GPS = 1460000000.0    # Covers all of O4a + O4b + O4c


def gps_to_btjd(gps_sec: float) -> float:
    t = Time(float(gps_sec), format="gps")
    return float(t.tdb.jd - 2457000.0)


def btjd_to_approx_sector(btjd: float) -> int:
    return int(round(65 + (btjd - TESS_S65_BTJD) / TESS_SEC_LEN_DAYS))


def http_get_bytes(url: str, timeout: int = 25) -> bytes:
    req = urllib.request.Request(url, headers={"User-Agent": "tess-astroloop/1.0"})
    with urllib.request.urlopen(req, timeout=timeout) as resp:
        return resp.read()


def http_get_json(url: str, timeout: int = 20) -> Any:
    return json.loads(http_get_bytes(url, timeout=timeout).decode("utf-8"))


def query_glade_range(
    d_min: float,
    d_max: float,
    kmag_max: float,
    min_abs_b: float,
    max_abs_b: float = 90.0,
    dec_max: float = 90.0,
    max_rows: int = 25000,
    cache_csv: Path | None = None,
) -> pd.DataFrame:
    """Query GLADE+ uniformly across ALL-SKY (split by Dec bands to prevent VizieR row_limit hemisphere bias)."""
    if cache_csv is not None and cache_csv.exists():
        return pd.read_csv(cache_csv)

    if dec_max < 89.9:
        dec_bands = [f"<{dec_max}"]
    else:
        dec_bands = ["-90..-30", "-30..0", "0..30", "30..90"]

    per_band_lim = max(12000, max_rows // len(dec_bands))
    parts: list[pd.DataFrame] = []
    for dband in dec_bands:
        v = Vizier(
            vizier_server="vizier.cfa.harvard.edu",
            columns=["GLADE+", "RAJ2000", "DEJ2000", "dL", "M*", "Kmag", "Bmag"],
            row_limit=per_band_lim,
            timeout=90,
        )
        tabs = v.query_constraints(
            catalog="VII/291/gladep",
            dL=f"{d_min}..{d_max}",
            Kmag=f"<{kmag_max}",
            DEJ2000=dband,
        )
        if tabs and len(tabs[0]) > 0:
            parts.append(tabs[0].to_pandas())

    if not parts:
        return pd.DataFrame()
    df = pd.concat(parts, ignore_index=True).drop_duplicates(subset=["GLADE+"]).dropna(subset=["RAJ2000", "DEJ2000", "dL"]).copy()
    df["RAJ2000"] = pd.to_numeric(df["RAJ2000"], errors="coerce")
    df["DEJ2000"] = pd.to_numeric(df["DEJ2000"], errors="coerce")
    df["dL"] = pd.to_numeric(df["dL"], errors="coerce")
    df["Kmag"] = pd.to_numeric(df["Kmag"], errors="coerce").fillna(kmag_max)
    df = df.dropna(subset=["RAJ2000", "DEJ2000", "dL"]).copy()

    sc = SkyCoord(df["RAJ2000"].to_numpy(), df["DEJ2000"].to_numpy(), unit="deg")
    df["abs_b"] = np.abs(sc.galactic.b.deg)
    m = (df["abs_b"] >= min_abs_b) & (df["abs_b"] < max_abs_b + 1e-6)
    if dec_max < 89.9:
        m &= df["DEJ2000"] < dec_max
    df = df[m].reset_index(drop=True)
    if cache_csv is not None:
        cache_csv.parent.mkdir(parents=True, exist_ok=True)
        df.to_csv(cache_csv, index=False)
    return df


def load_benchmark_exclusion_coords() -> SkyCoord | None:
    mp = ROOT / "data" / "benchmark_v2" / "benchmark_v2_manifest.json"
    if not mp.exists():
        return None
    data = json.loads(mp.read_text())
    ras, decs = [], []
    for key in ("real_sne", "quiet_galaxies", "dev_quiet", "lockbox_quiet", "items"):
        items = data.get(key)
        if isinstance(items, list):
            for it in items:
                if isinstance(it, dict) and "ra" in it and "dec" in it:
                    ras.append(float(it["ra"]))
                    decs.append(float(it["dec"]))
    # Also scan nested dicts if structured by split
    for v in data.values():
        if isinstance(v, dict):
            for vv in v.values():
                if isinstance(vv, list):
                    for it in vv:
                        if isinstance(it, dict) and "ra" in it and "dec" in it:
                            ras.append(float(it["ra"]))
                            decs.append(float(it["dec"]))
    if not ras:
        return None
    return SkyCoord(ras, decs, unit="deg")


def filter_benchmark_exclusions(df: pd.DataFrame, excl: SkyCoord | None, min_sep_deg: float = 0.08) -> pd.DataFrame:
    if excl is None or len(df) == 0:
        return df
    sc = SkyCoord(df["ra"].to_numpy(dtype=np.float64), df["dec"].to_numpy(dtype=np.float64), unit="deg")
    _, sep2d, _ = sc.match_to_catalog_sky(excl)
    keep = sep2d.deg >= min_sep_deg
    return df[keep].reset_index(drop=True)


def evaluate_skymap_at_galaxies(fits_bytes: bytes, ras: np.ndarray, decs: np.ndarray) -> tuple[np.ndarray, float, float, float]:
    """Evaluate a GraceDB HEALPix FITS skymap (flat or UNIQ multi-order) at galaxy (ra, dec) arrays.

    Returns:
      prob_per_deg2 (np.ndarray): probability density at each galaxy (0 outside 90% credible region)
      dist_mean (float): skymap DISTMEAN Mpc (or nan)
      dist_std (float): skymap DISTSTD Mpc (or nan)
      area90_deg2 (float): approximate 90% credible sky area in deg^2
    """
    raw = gzip.decompress(fits_bytes) if fits_bytes[:2] == b"\x1f\x8b" else fits_bytes
    with fits.open(io.BytesIO(raw)) as hdul:
        hdr = hdul[1].header
        data = hdul[1].data
        cols = [c.upper() for c in data.names]
        dist_mean = float(hdr.get("DISTMEAN", np.nan))
        dist_std = float(hdr.get("DISTSTD", np.nan))
        ordering = str(hdr.get("ORDERING", "NESTED")).strip().upper()

        if "PROB" in cols:
            prob = np.asarray(data["PROB"], dtype=np.float64).ravel()
            nside = int(hdr.get("NSIDE", int(round(math.sqrt(len(prob) / 12.0)))))
            hp = HEALPix(nside=nside, order="nested" if "NEST" in ordering else "ring", frame="icrs")
            pix_area_deg2 = float(hp.pixel_area.to_value(u.deg**2))

            # Find 90% credible threshold
            order_idx = np.argsort(prob)[::-1]
            csum = np.cumsum(prob[order_idx])
            n90 = int(np.searchsorted(csum, 0.90)) + 1
            n90 = min(n90, len(prob))
            p_thresh = float(prob[order_idx[n90 - 1]])
            area90 = float(n90 * pix_area_deg2)

            gal_pix = hp.lonlat_to_healpix(ras * u.deg, decs * u.deg)
            gal_p = prob[gal_pix]
            out = np.where(gal_p >= p_thresh, gal_p / max(pix_area_deg2, 1e-9), 0.0)
            return out, dist_mean, dist_std, area90

        if "UNIQ" in cols and "PROBDENSITY" in cols:
            # Multi-order MOC skymap: project to NSIDE=128 nested (~0.21 deg^2/pixel) for fast exact lookup
            uniq = np.asarray(data["UNIQ"], dtype=np.int64)
            pdens = np.asarray(data["PROBDENSITY"], dtype=np.float64)  # per steradian
            level = (np.floor(np.log2(uniq / 4.0)) // 2).astype(np.int64)
            ipix = uniq - 4 * (4**level)
            pix_sr = (4.0 * math.pi) / (12.0 * (4.0**level))
            probs = pdens * pix_sr

            order_idx = np.argsort(probs)[::-1]
            csum = np.cumsum(probs[order_idx])
            n90 = int(np.searchsorted(csum, 0.90)) + 1
            n90 = min(n90, len(probs))
            area90 = float(np.sum(pix_sr[order_idx[:n90]]) * (180.0 / math.pi) ** 2)
            # Keep MOC tiles inside 90% contour
            in90 = np.zeros(len(probs), dtype=bool)
            in90[order_idx[:n90]] = True

            # Evaluate at each galaxy by matching against the tile's level
            # Use max level <= 11 (nside=2048) via binary search on sorted nested ranges
            max_lvl = int(np.max(level))
            hp_max = HEALPix(nside=2**max_lvl, order="nested", frame="icrs")
            gal_ipix_max = hp_max.lonlat_to_healpix(ras * u.deg, decs * u.deg).astype(np.int64)

            shift = 2 * (max_lvl - level)
            lo = ipix << shift
            hi = (ipix + 1) << shift
            sort_lo = np.argsort(lo)
            lo_s = lo[sort_lo]
            hi_s = hi[sort_lo]
            in90_s = in90[sort_lo]
            pdens_deg2_s = pdens[sort_lo] / ((180.0 / math.pi) ** 2)

            pos = np.searchsorted(lo_s, gal_ipix_max, side="right") - 1
            valid = (pos >= 0) & (pos < len(lo_s))
            out = np.zeros(len(ras), dtype=np.float64)
            v_idx = np.where(valid)[0]
            p_v = pos[v_idx]
            hit = (gal_ipix_max[v_idx] < hi_s[p_v]) & in90_s[p_v]
            out[v_idx[hit]] = pdens_deg2_s[p_v[hit]]
            return out, dist_mean, dist_std, area90

    return np.zeros(len(ras), dtype=np.float64), float("nan"), float("nan"), float("nan")


def inspect_gracedb_superevent(se: dict[str, Any]) -> dict[str, Any] | None:
    """Check one O4 ADVOK superevent for NS/remnant probability and locate its best skymap URL."""
    sid = se["superevent_id"]
    t0_gps = float(se.get("t_0", 0.0))
    files_url = se.get("links", {}).get("files")
    if not files_url:
        return None
    try:
        files = http_get_json(files_url, timeout=15)
    except Exception:
        return None

    # Prefer latest em_bright & p_astro JSONs
    has_ns = 0.0
    has_rem = 0.0
    p_bns = 0.0
    p_nsbh = 0.0

    eb_keys = [k for k in files if k.endswith("em_bright.json") and "," not in k]
    for pref in ("Bilby.em_bright.json", "em_bright.json"):
        if pref in files:
            eb_keys.insert(0, pref)
    if eb_keys:
        try:
            eb = http_get_json(files[eb_keys[0]], timeout=12)
            has_ns = max(has_ns, float(eb.get("HasNS", 0.0)))
            has_rem = max(has_rem, float(eb.get("HasRemnant", 0.0)))
        except Exception:
            pass

    pa_keys = [k for k in files if k.endswith("p_astro.json") and "," not in k]
    for pref in ("p_astro.json", "pycbc.p_astro.json", "gstlal.p_astro.json", "spiir.p_astro.json", "mbta.p_astro.json"):
        if pref in files:
            pa_keys.insert(0, pref)
    if pa_keys:
        try:
            pa = http_get_json(files[pa_keys[0]], timeout=12)
            p_bns = max(p_bns, float(pa.get("BNS", 0.0)))
            p_nsbh = max(p_nsbh, float(pa.get("NSBH", 0.0)))
        except Exception:
            pass

    ns_score = max(has_ns, p_bns + p_nsbh, has_rem)
    if ns_score < 0.05:
        return None

    # Locate best skymap (prefer flat bayestar.fits.gz or Bilby.fits.gz, else multiorder)
    skymap_url = None
    skymap_name = None
    for cand in (
        "Bilby.fits.gz",
        "bayestar.fits.gz",
        "Bilby.multiorder.fits",
        "bayestar.multiorder.fits",
    ):
        if cand in files:
            skymap_url = files[cand]
            skymap_name = cand
            break
    if skymap_url is None:
        for k, u_val in files.items():
            if (k.endswith(".fits.gz") or k.endswith(".multiorder.fits")) and "," not in k:
                skymap_url = u_val
                skymap_name = k
                break
    if skymap_url is None:
        return None

    btjd = gps_to_btjd(t0_gps)
    return {
        "superevent_id": sid,
        "t0_gps": t0_gps,
        "btjd": round(btjd, 4),
        "approx_sector": btjd_to_approx_sector(btjd),
        "has_ns": round(has_ns, 4),
        "has_remnant": round(has_rem, 4),
        "p_bns": round(p_bns, 4),
        "p_nsbh": round(p_nsbh, 4),
        "ns_score": round(ns_score, 4),
        "skymap_name": skymap_name,
        "skymap_url": skymap_url,
    }


def build_tier1_gw_o4(
    glade_250: pd.DataFrame,
    max_per_event: int = 180,
    max_total: int = 1500,
    events_out_json: Path | None = None,
    cache_ns_json: Path | None = None,
) -> pd.DataFrame:
    """Tier 1: Match all O4 NS-bearing LIGO/Virgo/KAGRA events against GLADE+ & TESS Cycles 5-8."""
    if cache_ns_json is not None and cache_ns_json.exists():
        ns_events = json.loads(cache_ns_json.read_text())
        print(f"[Tier 1] Loaded {len(ns_events)} cached O4 NS-bearing events from {cache_ns_json.name}", flush=True)
    else:
        print("[Tier 1] Querying GraceDB for O4 significant (ADVOK) superevents...", flush=True)
        q = urllib.parse.quote(f"category: Production ADVOK {int(O4_START_GPS)} .. {int(O4_END_GPS)}")
        url = f"https://gracedb.ligo.org/api/superevents/?count=500&query={q}"
        data = http_get_json(url, timeout=25)
        superevents = data.get("superevents", [])
        print(f"  Found {len(superevents)} confirmed O4 ADVOK superevents; filtering NS-bearing events...", flush=True)

        ns_events: list[dict[str, Any]] = []
        with concurrent.futures.ThreadPoolExecutor(max_workers=12) as pool:
            futs = [pool.submit(inspect_gracedb_superevent, se) for se in superevents]
            for fut in concurrent.futures.as_completed(futs):
                ev = fut.result()
                if ev is not None:
                    ns_events.append(ev)

        ns_events.sort(key=lambda e: (-e["ns_score"], e["t0_gps"]))
        if cache_ns_json is not None:
            cache_ns_json.parent.mkdir(parents=True, exist_ok=True)
            cache_ns_json.write_text(json.dumps(ns_events, indent=2))
        print(f"  Identified {len(ns_events)} O4 NS-bearing events (HasNS or BNS+NSBH >= 5%).", flush=True)

    # Precompute TESS sector boresights for ultra-fast (<2 ms) exact 56-deg FOV pre-filtering
    sec_to_bore: dict[int, tuple[float, float]] = {}
    for s_val, ra_b, dec_b in zip(
        TESS_Spacecraft_Pointing_Data.sectors,
        TESS_Spacecraft_Pointing_Data.ras,
        TESS_Spacecraft_Pointing_Data.decs,
    ):
        sec_to_bore[int(s_val)] = (float(ra_b), float(dec_b))

    ras_g = glade_250["RAJ2000"].to_numpy(dtype=np.float64)
    decs_g = glade_250["DEJ2000"].to_numpy(dtype=np.float64)
    dl_g = glade_250["dL"].to_numpy(dtype=np.float64)
    kmag_g = glade_250["Kmag"].to_numpy(dtype=np.float64)
    # Unit vectors for fast exact dot-product angular separation
    ra_rad = np.radians(ras_g)
    dec_rad = np.radians(decs_g)
    ux_g = np.cos(dec_rad) * np.cos(ra_rad)
    uy_g = np.cos(dec_rad) * np.sin(ra_rad)
    uz_g = np.sin(dec_rad)
    cos_56 = math.cos(math.radians(56.0))

    all_rows: list[dict[str, Any]] = []
    event_summaries: list[dict[str, Any]] = []

    for ev in ns_events:
        sid = ev["superevent_id"]
        try:
            fbytes = http_get_bytes(ev["skymap_url"], timeout=30)
            p_deg2, dmean, dstd, area90 = evaluate_skymap_at_galaxies(fbytes, ras_g, decs_g)
        except Exception as exc:
            print(f"    [skip {sid}] skymap error: {exc}", flush=True)
            continue

        ev["dist_mean_mpc"] = round(dmean, 1) if np.isfinite(dmean) else None
        ev["dist_std_mpc"] = round(dstd, 1) if np.isfinite(dstd) else None
        ev["area90_deg2"] = round(area90, 1) if np.isfinite(area90) else None

        # Skip events clearly beyond TESS kilonova reach (>340 Mpc at -2 sigma)
        if np.isfinite(dmean) and np.isfinite(dstd) and (dmean - 2.0 * dstd) > 340.0:
            ev["tess_hosts"] = 0
            ev["note"] = "beyond_340Mpc"
            event_summaries.append(ev)
            continue

        # Exact 56-deg FOV pre-filter around TESS boresights for {approx_sector - 1, approx_sector, approx_sector + 1}
        s_approx = int(ev["approx_sector"])
        sec_lo, sec_hi = max(56, s_approx - 1), min(99, s_approx + 1)
        near_tess = np.zeros(len(ras_g), dtype=bool)
        for s_try in range(sec_lo, sec_hi + 1):
            if s_try in sec_to_bore:
                rb, db = sec_to_bore[s_try]
                r_r, d_r = math.radians(rb), math.radians(db)
                dot = ux_g * (math.cos(d_r) * math.cos(r_r)) + uy_g * (math.cos(d_r) * math.sin(r_r)) + uz_g * math.sin(d_r)
                near_tess |= dot >= cos_56

        # Select galaxies inside 90% sky contour, near TESS FOV, AND consistent with 2.5-sigma GW distance
        m = (p_deg2 > 0.0) & near_tess
        if np.isfinite(dmean) and np.isfinite(dstd) and dstd > 0:
            d_lo = max(10.0, dmean - 2.5 * dstd)
            d_hi = min(260.0, dmean + 2.5 * dstd)
            m &= (dl_g >= d_lo) & (dl_g <= d_hi)

        idx_in = np.where(m)[0]
        if len(idx_in) == 0:
            ev["tess_hosts"] = 0
            event_summaries.append(ev)
            continue

        # Fast pre-ranking among TESS-FOV galaxies only (keeps top 3,000 if huge skymap)
        if len(idx_in) > 3000:
            pre_lk = 10.0 ** (-0.4 * (kmag_g[idx_in] - 10.0))
            pre_score = (p_deg2[idx_in] * pre_lk) / np.maximum(dl_g[idx_in] / 50.0, 0.25)
            top_k = np.argsort(pre_score)[::-1][:3000]
            idx_in = idx_in[top_k]

        # Map TESS-FOV inside-contour galaxies through tess-point
        outID, _, _, outSec, outCam, outCcd, outCol, outRow, _ = tess_stars2px_function_entry(
            idx_in.astype(np.int64), ras_g[idx_in], decs_g[idx_in]
        )
        ok = (
            (outSec >= sec_lo)
            & (outSec <= sec_hi)
            & (outCol >= 55)
            & (outCol <= 2080)
            & (outRow >= 15)
            & (outRow <= 2033)
        )
        if not np.any(ok):
            ev["tess_hosts"] = 0
            event_summaries.append(ev)
            continue

        hit_idx = outID[ok]
        hit_sec = outSec[ok]
        hit_cam = outCam[ok]
        hit_ccd = outCcd[ok]

        # Prioritize by: NS prob * 2D skymap density * L_K / dL^2 (with bonus for exact sector match)
        lk_flux = 10.0 ** (-0.4 * (kmag_g[hit_idx] - 10.0))
        sec_bonus = np.where(hit_sec == s_approx, 2.0, 1.0)
        prio = (1000.0 * ev["ns_score"] * p_deg2[hit_idx] * lk_flux * sec_bonus) / np.maximum(dl_g[hit_idx] / 50.0, 0.25)

        order = np.argsort(prio)[::-1]
        picked_for_ev = 0
        seen_gs: set[tuple[int, int]] = set()
        for k in order:
            gi = int(hit_idx[k])
            sec = int(hit_sec[k])
            gid = int(glade_250.iloc[gi]["GLADE+"])
            if (gid, sec) in seen_gs:
                continue
            seen_gs.add((gid, sec))
            all_rows.append(
                {
                    "cube_id": f"T1_{sid}_G{gid}_S{sec:02d}",
                    "tier": "tier1_gw_o4",
                    "glade_id": gid,
                    "ra": float(ras_g[gi]),
                    "dec": float(decs_g[gi]),
                    "sector": sec,
                    "camera": int(hit_cam[k]),
                    "ccd": int(hit_ccd[k]),
                    "dL_mpc": float(dl_g[gi]),
                    "kmag": float(kmag_g[gi]),
                    "abs_b": float(glade_250.iloc[gi]["abs_b"]),
                    "gw_event": sid,
                    "gw_btjd": float(ev["btjd"]),
                    "priority": float(1e6 + prio[k]),  # Tier 1 always top priority
                }
            )
            picked_for_ev += 1
            if picked_for_ev >= max_per_event:
                break

        ev["tess_hosts"] = picked_for_ev
        event_summaries.append(ev)
        print(
            f"    {sid} (S~{s_approx} | NS={ev['ns_score']:.2f} | d={ev['dist_mean_mpc']} Mpc | A90={ev['area90_deg2']} deg2) -> {picked_for_ev} TESS hosts",
            flush=True,
        )

    if events_out_json is not None:
        events_out_json.parent.mkdir(parents=True, exist_ok=True)
        events_out_json.write_text(json.dumps(event_summaries, indent=2))

    df_t1 = pd.DataFrame(all_rows)
    if len(df_t1) > 0:
        df_t1 = df_t1.sort_values("priority", ascending=False).head(max_total).reset_index(drop=True)
    print(f"[Tier 1] Total O4 GW x TESS galaxy-sector targets: {len(df_t1)}", flush=True)
    return df_t1


def map_glade_to_tess(
    df: pd.DataFrame,
    tier: str,
    prefix: str,
    sector_ranges: list[tuple[int, int]],
    max_targets: int,
    cycle58_boost: float = 1.5,
) -> pd.DataFrame:
    if len(df) == 0:
        return pd.DataFrame()
    # Pre-rank top 9,000 highest L_K / sqrt(dL) galaxies before tess-point (5x faster, still yields >10k galaxy-sectors)
    if len(df) > 9000:
        km = pd.to_numeric(df["Kmag"], errors="coerce").fillna(13.8)
        dl0 = pd.to_numeric(df["dL"], errors="coerce").fillna(100.0).clip(lower=10.0)
        pre_p = (10.0 ** (-0.4 * (km - 10.0))) / np.sqrt(dl0 / 40.0)
        df = df.iloc[np.argsort(pre_p.to_numpy())[::-1][:9000]].reset_index(drop=True)
    ids = np.arange(len(df), dtype=np.int64)
    outID, _, _, outSec, outCam, outCcd, outCol, outRow, _ = tess_stars2px_function_entry(
        ids, df["RAJ2000"].to_numpy(dtype=np.float64), df["DEJ2000"].to_numpy(dtype=np.float64)
    )
    sec_ok = np.zeros(len(outSec), dtype=bool)
    for s_lo, s_hi in sector_ranges:
        sec_ok |= (outSec >= s_lo) & (outSec <= s_hi)

    ok = sec_ok & (outCol >= 65) & (outCol <= 2070) & (outRow >= 20) & (outRow <= 2028)
    hits = df.iloc[outID[ok]].copy().reset_index(drop=True)
    hits["sector"] = outSec[ok].astype(int)
    hits["camera"] = outCam[ok].astype(int)
    hits["ccd"] = outCcd[ok].astype(int)

    hits["Kmag"] = pd.to_numeric(hits["Kmag"], errors="coerce").fillna(13.8)
    dl = pd.to_numeric(hits["dL"], errors="coerce").fillna(100.0).clip(lower=10.0)
    c_boost = np.where(hits["sector"] >= 56, cycle58_boost, 1.0)
    hits["priority"] = c_boost * (10.0 ** (-0.4 * (hits["Kmag"] - 10.0))) / np.sqrt(dl / 40.0)
    hits = hits.sort_values("priority", ascending=False).drop_duplicates(subset=["GLADE+", "sector"])
    hits = hits.head(max_targets).reset_index(drop=True)

    return pd.DataFrame(
        {
            "cube_id": [f"{prefix}_G{int(r['GLADE+'])}_S{int(r['sector']):02d}" for _, r in hits.iterrows()],
            "tier": tier,
            "glade_id": hits["GLADE+"].astype(int),
            "ra": hits["RAJ2000"].astype(float),
            "dec": hits["DEJ2000"].astype(float),
            "sector": hits["sector"].astype(int),
            "camera": hits["camera"].astype(int),
            "ccd": hits["ccd"].astype(int),
            "dL_mpc": hits["dL"].astype(float),
            "kmag": hits["Kmag"].astype(float),
            "abs_b": hits["abs_b"].astype(float),
            "gw_event": "",
            "gw_btjd": np.nan,
            "priority": hits["priority"].astype(float),
        }
    )


def deduplicate_cross_tier(df: pd.DataFrame, sep_arcsec: float = 15.0) -> pd.DataFrame:
    """Remove duplicate galaxy-sectors within sep_arcsec in the same sector (preserving Tier 1 > 2 > 3 > 4 order)."""
    if len(df) <= 1:
        return df
    keep = np.ones(len(df), dtype=bool)
    sep_deg = sep_arcsec / 3600.0
    for sec, grp in df.groupby("sector", sort=False):
        idxs = grp.index.to_numpy()
        if len(idxs) <= 1:
            continue
        ras = grp["ra"].to_numpy(dtype=np.float64)
        decs = grp["dec"].to_numpy(dtype=np.float64)
        cos_d = np.cos(np.radians(decs))
        accepted: list[int] = []
        for k in range(len(idxs)):
            dup = False
            for j in accepted:
                d_dec = abs(decs[k] - decs[j])
                if d_dec < sep_deg:
                    d_ra = abs(((ras[k] - ras[j] + 180.0) % 360.0) - 180.0) * cos_d[k]
                    if math.hypot(d_ra, d_dec) < sep_deg:
                        dup = True
                        break
            if dup:
                keep[idxs[k]] = False
            else:
                accepted.append(k)
    dropped = int(np.sum(~keep))
    if dropped > 0:
        print(f"Cross-tier spatial dedup (<{sep_arcsec:.0f}\" per sector): removed {dropped} overlaps.", flush=True)
    return df[keep].reset_index(drop=True)


def main() -> None:
    ap = argparse.ArgumentParser(description="Build all 4 TESS discovery tiers into runs/discovery_hub.db")
    ap.add_argument("--db", type=Path, default=ROOT / "runs" / "discovery_hub.db")
    ap.add_argument("--cache-dir", type=Path, default=ROOT / "runs" / "tier_catalog_cache")
    ap.add_argument("--t1-max-per-event", type=int, default=180)
    ap.add_argument("--t1-max-total", type=int, default=1500)
    ap.add_argument("--t2-max", type=int, default=2500)
    ap.add_argument("--t3-max", type=int, default=2500)
    ap.add_argument("--t4-max", type=int, default=2500)
    ap.add_argument("--skip-tier1", action="store_true", help="Skip Tier 1 O4 GW rebuild when expanding Tiers 2-4 for Phase 2")
    args = ap.parse_args()

    args.cache_dir.mkdir(parents=True, exist_ok=True)
    excl = load_benchmark_exclusion_coords()
    print(f"Benchmark v2 exclusion coordinates loaded: {len(excl) if excl is not None else 0}", flush=True)

    # 1. Tier 1: O4 GW BNS/NSBH/MassGap
    if args.skip_tier1:
        df_t1 = pd.DataFrame()
        print("\n--- Skipping Tier 1 (--skip-tier1; already complete in hub) ---", flush=True)
    else:
        print("\n--- Building Tier 1 (O4 GW Kilonovae) ---", flush=True)
        glade_gw = query_glade_range(
            d_min=10.0, d_max=250.0, kmag_max=14.2, min_abs_b=5.0, max_rows=60000,
            cache_csv=args.cache_dir / "glade_10_250_k142.csv",
        )
        print(f"  GLADE+ 10-250 Mpc pool: {len(glade_gw)} galaxies", flush=True)
        df_t1 = build_tier1_gw_o4(
            glade_gw,
            max_per_event=args.t1_max_per_event,
            max_total=args.t1_max_total,
            events_out_json=ROOT / "runs" / "tier1_gw_o4_events.json",
            cache_ns_json=args.cache_dir / "gracedb_o4_ns_events.json",
        )

    # 2. Tier 2: Southern ZTF-blind sky (Dec < -30, 10-120 Mpc, |b| >= 15, Cycles 5-8 + Cycles 1-4)
    print("\n--- Building Tier 2 (Southern ZTF-Blind 3D) ---", flush=True)
    glade_south = query_glade_range(
        d_min=10.0, d_max=120.0, kmag_max=13.8, min_abs_b=15.0, dec_max=-30.0, max_rows=20000,
        cache_csv=args.cache_dir / "glade_south_dec30.csv",
    )
    print(f"  GLADE+ Southern (Dec < -30, 10-120 Mpc) pool: {len(glade_south)} galaxies", flush=True)
    df_t2 = map_glade_to_tess(
        glade_south,
        tier="tier2_south_ztfblind",
        prefix="T2S",
        sector_ranges=[(56, 98), (1, 13), (27, 39)],
        max_targets=args.t2_max + 200,
        cycle58_boost=1.8,
    )
    print(f"[Tier 2] Mapped {len(df_t2)} Southern ZTF-blind galaxy-sectors.", flush=True)

    # 3. Tier 3: Deep Volume Shell (100-200 Mpc, K < 14.0, |b| >= 15, Cycles 5-8)
    print("\n--- Building Tier 3 (Deep 100-200 Mpc Shell) ---", flush=True)
    glade_deep = query_glade_range(
        d_min=100.0, d_max=200.0, kmag_max=14.0, min_abs_b=15.0, max_rows=35000,
        cache_csv=args.cache_dir / "glade_deep_100_200.csv",
    )
    print(f"  GLADE+ Deep (100-200 Mpc) pool: {len(glade_deep)} galaxies", flush=True)
    df_t3 = map_glade_to_tess(
        glade_deep,
        tier="tier3_deep_100_200mpc",
        prefix="T3D",
        sector_ranges=[(56, 98)],
        max_targets=args.t3_max + 200,
    )
    print(f"[Tier 3] Mapped {len(df_t3)} Deep 100-200 Mpc galaxy-sectors.", flush=True)

    # 4. Tier 4: Dusty Low-Galactic-Latitude (5 <= |b| < 15, 10-150 Mpc, K < 13.5, Cycles 5-8)
    print("\n--- Building Tier 4 (Dusty Low-|b| Band) ---", flush=True)
    glade_lowb = query_glade_range(
        d_min=10.0, d_max=150.0, kmag_max=13.5, min_abs_b=5.0, max_abs_b=15.0, max_rows=20000,
        cache_csv=args.cache_dir / "glade_lowb_5_15.csv",
    )
    print(f"  GLADE+ Dusty Low-|b| (5-15 deg) pool: {len(glade_lowb)} galaxies", flush=True)
    df_t4 = map_glade_to_tess(
        glade_lowb,
        tier="tier4_dusty_lowb",
        prefix="T4B",
        sector_ranges=[(56, 98)],
        max_targets=args.t4_max + 200,
    )
    print(f"[Tier 4] Mapped {len(df_t4)} Dusty Low-|b| galaxy-sectors.", flush=True)

    # Combine in strict Tier priority order, remove Benchmark v2 exclusions, deduplicate <15", then cap per tier
    combined = pd.concat([df_t1, df_t2, df_t3, df_t4], ignore_index=True)
    combined = filter_benchmark_exclusions(combined, excl, min_sep_deg=0.08)
    combined = deduplicate_cross_tier(combined, sep_arcsec=15.0)

    caps = {
        "tier1_gw_o4": args.t1_max_total,
        "tier2_south_ztfblind": args.t2_max,
        "tier3_deep_100_200mpc": args.t3_max,
        "tier4_dusty_lowb": args.t4_max,
    }
    final_parts = []
    for tname, cap in caps.items():
        sub = combined[combined["tier"] == tname].head(cap)
        final_parts.append(sub)
    final_df = pd.concat(final_parts, ignore_index=True)

    # Convert to dict rows & upsert into DiscoveryHub
    rows = []
    for r in final_df.to_dict(orient="records"):
        if pd.isna(r.get("gw_btjd")):
            r["gw_btjd"] = None
        rows.append(r)

    hub = DiscoveryHub(args.db)
    inserted = hub.upsert_targets(rows)
    hub.log_reflection(
        category="pipeline_4tier_init",
        observation=f"Initialized 4-tier discovery hub with {len(final_df)} targets across O4 GW, Southern ZTF-blind, Deep 100-200 Mpc, and Dusty Low-|b| tiers; full 3D AstroLoopCube + dual-track slow-SN enabled on every galaxy.",
        proposed_fix="Track per-tier false-alarm modes (especially Tier 4 galactic crowding & Tier 2/3 Cycles 5-8 thermal steps) to inform v6.0 architecture.",
        tier="all",
    )
    summary = hub.get_summary()
    hub.close()

    print(f"\n=== Discovery Hub Ready: {args.db} (inserted {inserted} new targets) ===", flush=True)
    for t in summary["tiers"]:
        print(
            f"  {t['tier']:24s}: total={t['total']:4d}  pending={t['pending']:4d}  sectors=S{t['min_sec']}-S{t['max_sec']}",
            flush=True,
        )


if __name__ == "__main__":
    main()
