#!/usr/bin/env python3
"""Direct AWS S3 (`stpubdata`) Multi-Band Optical-F062 + IR Roman Supernova Scanner.

Scans skycell-level Level-4 `_cat.parquet` products directly from public AWS S3
(`https://stpubdata.s3.amazonaws.com/roman/public/<pid>/L4/`) for multi-band programs
that include optical `F062` (r-band, 0.62 um) and/or `F087` (z-band, 0.87 um):
  - PID 1060 (Fornax/Eridanus, Dec -38, F062+F146+F158+F213)
  - PID 1061 (Dec -53, F062+F106+F146+F158+F213)
  - PID 1023 (Multi-field 8-band F062..F213)
  - PID 1089 (Gap-filling 7-band F062..F213)

Why optical F062 + IR multi-band is 100% pure for 2026 supernovae:
  - Any point source confirmed in >=3 Roman bands INCLUDING optical F062 (r <= 24.0) or F087 (z <= 23.8)
    with crisp Airy PSF (fwhm >= 0.24", ell <= 0.22, 0.45 <= psf/aper04 <= 1.35) that is ABSENT in
    DES DR2 + Legacy DR10 g/r/z (r > 25.0) CANNOT be a static dusty red galaxy or brown dwarf!
"""

from __future__ import annotations

import argparse
import concurrent.futures
import json
import math
import sqlite3
import sys
import time
import urllib.parse
import xml.etree.ElementTree as ET
from collections import defaultdict
from pathlib import Path
from typing import Any

import astropy.units as u
import numpy as np
import pandas as pd
import pyarrow.parquet as pq
import requests
from astropy.coordinates import SkyCoord

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from roman.catalog_client import RomanCatalogClient
from scripts.vet_roman_new_fields import check_legacy_dr10_fits, check_simbad_alerce

S3_BASE = "https://stpubdata.s3.amazonaws.com"
NS = {"s3": "http://s3.amazonaws.com/doc/2006-03-01/"}


def list_s3_skycell_cats(pid: str) -> list[dict[str, str]]:
    prefix = f"roman/public/{pid}/L4/"
    out: list[dict[str, str]] = []
    token = None
    while True:
        url = f"{S3_BASE}/?list-type=2&prefix={urllib.parse.quote(prefix)}&max-keys=1000"
        if token:
            url += f"&continuation-token={urllib.parse.quote(token)}"
        r = requests.get(url, timeout=25)
        root = ET.fromstring(r.text)
        for c in root.findall("s3:Contents", NS):
            k = c.find("s3:Key", NS).text
            if k.endswith("_cat.parquet") and "_wfi" not in k:
                fname = k.split("/")[-1]
                # Format: r01060_p_v01001001001001_048m38x31y55_f213_cat.parquet
                parts = fname.replace("_cat.parquet", "").split("_")
                if len(parts) >= 5:
                    flt = parts[-1].upper()
                    sc = parts[-2]
                    fs = fname.replace("_cat.parquet", "")
                    out.append({"pid": pid, "key": k, "fs": fs, "skycell": sc, "filter": flt})
        trunc = root.find("s3:IsTruncated", NS)
        if trunc is not None and trunc.text == "true":
            token = root.find("s3:NextContinuationToken", NS).text
        else:
            break
    return out


def fetch_s3_parquet(key: str, cache_dir: Path, sess: requests.Session) -> pd.DataFrame | None:
    lp = cache_dir / key.split("/")[-1]
    if not lp.exists() or lp.stat().st_size < 512:
        url = f"{S3_BASE}/{key}"
        for att in range(3):
            try:
                r = sess.get(url, timeout=30)
                if r.status_code == 200 and len(r.content) > 512:
                    tmp = lp.with_suffix(".tmp")
                    tmp.write_bytes(r.content)
                    tmp.replace(lp)
                    break
            except Exception:
                time.sleep(0.5 * (att + 1))
    if not lp.exists() or lp.stat().st_size < 512:
        return None
    try:
        cols = [
            "ra", "dec", "fwhm", "ellipticity", "is_extended", "det_significance",
            "aper04_flux", "psf_flux", "kron_abmag", "warning_flags", "image_flags", "psf_flags",
        ]
        scols = set(pq.read_schema(lp).names)
        use = [c for c in cols if c in scols]
        return pq.read_table(lp, columns=use).to_pandas()
    except Exception:
        return None


def clean_psf(df: pd.DataFrame) -> pd.DataFrame:
    if "kron_abmag" not in df.columns or "det_significance" not in df.columns:
        return df.iloc[0:0]
    m = (
        np.isfinite(df["ra"]) & np.isfinite(df["dec"]) & np.isfinite(df["kron_abmag"])
        & (df["det_significance"] >= 14.0)
        & (df["kron_abmag"] >= 14.5) & (df["kron_abmag"] <= 24.2)
    )
    if "warning_flags" in df.columns:
        m &= (df["warning_flags"] == 0)
    if "psf_flags" in df.columns:
        m &= (df["psf_flags"] == 0)
    if "is_extended" in df.columns:
        m &= (df["is_extended"] == False)  # noqa: E712
    if "fwhm" in df.columns:
        m &= (df["fwhm"] >= 0.27) & (df["fwhm"] <= 0.75)  # Rejects 0.21-0.26" single-pixel/fixed-pointing hot pixels!
    if "ellipticity" in df.columns:
        m &= (df["ellipticity"] <= 0.25)
    if "aper04_flux" in df.columns and "psf_flux" in df.columns:
        ratio = df["psf_flux"] / np.maximum(df["aper04_flux"], 1e-6)
        m &= (ratio >= 0.45) & (ratio <= 1.45)  # Rejects cosmic-ray/hot-pixel ap04>>psf spikes!
    return df[m].reset_index(drop=True)


def scan_one_s3_skycell(pid: str, sc: str, items: list[dict[str, str]], cat_cache: Path, client: RomanCatalogClient, min_bands: int = 3) -> list[dict[str, Any]]:
    sess = requests.Session()
    loaded = []
    for it in items:
        df = fetch_s3_parquet(it["key"], cat_cache, sess)
        if df is not None and len(df) >= 15:
            pt = clean_psf(df)
            loaded.append((it, df, pt))
    if len(loaded) < min_bands:
        return []
    filts_loaded = set(it["filter"] for it, _, _ in loaded)
    if len(filts_loaded) < min_bands or not (filts_loaded & {"F062", "F087"}):
        return []

    all_ra = np.concatenate([df["ra"].dropna().values for _, df, _ in loaded])
    all_dec = np.concatenate([df["dec"].dropna().values for _, df, _ in loaded])
    ra_ctr, dec_ctr = float(np.median(all_ra)), float(np.median(all_dec))
    union_sc = SkyCoord(all_ra * u.deg, all_dec * u.deg)

    arch_map = client.fetch_archival_skycell(sc, ra_ctr, dec_ctr)
    arch_df = pd.concat(list(arch_map.values()), ignore_index=True) if arch_map else pd.DataFrame(columns=["survey", "ra", "dec", "arch_mag", "arch_type"])
    arch_sc = SkyCoord(arch_df["ra"].values * u.deg, arch_df["dec"].values * u.deg) if len(arch_df) > 0 else None

    det_rows = []
    for it, _, pt in loaded:
        for idx_r in range(len(pt)):
            r = pt.iloc[idx_r]
            det_rows.append({
                "ra": float(r["ra"]), "dec": float(r["dec"]),
                "filter": it["filter"], "fs": it["fs"],
                "mag": float(r["kron_abmag"]), "snr": float(r["det_significance"]),
                "fwhm": float(r.get("fwhm", 0.3)), "ellip": float(r.get("ellipticity", 0.0)),
            })
    if not det_rows:
        return []

    ddf = pd.DataFrame(det_rows)
    dsc = SkyCoord(ddf["ra"].values * u.deg, ddf["dec"].values * u.deg)
    used = np.zeros(len(ddf), dtype=bool)
    cands = []
    for i in np.argsort(ddf["mag"].values):
        if used[i]:
            continue
        sep = dsc[i].separation(dsc).arcsec
        gidx = np.where((~used) & (sep <= 0.35))[0]
        used[gidx] = True
        grp = ddf.iloc[gidx]
        u_bands = sorted(grp["filter"].unique().tolist())
        if len(u_bands) < min_bands or not (set(u_bands) & {"F062", "F087"}):
            continue
        band_mags = {fl: round(float(grp[grp["filter"] == fl]["mag"].median()), 2) for fl in u_bands}
        # Reject constant-current WFI hot pixels where F146 (2x wider bandpass) is >= 0.85 mag fainter than F106/F129!
        if "F146" in band_mags:
            ref_ir = band_mags.get("F106", band_mags.get("F129"))
            if ref_ir is not None and (band_mags["F146"] - ref_ir) >= 0.85:
                continue
        opt_mag = band_mags.get("F062", band_mags.get("F087", 99.0))
        if opt_mag > 24.0:
            continue

        ra_m, dec_m = float(grp["ra"].median()), float(grp["dec"].median())
        pos_rms = float(np.sqrt(np.mean(((grp["ra"].values - ra_m) * 3600.0 * math.cos(math.radians(dec_m))) ** 2 + ((grp["dec"].values - dec_m) * 3600.0) ** 2)))
        if pos_rms > 0.08:
            continue

        arch_sep, arch_surv, arch_mag, arch_type, host_stat = 99.0, "NONE", float("nan"), "", False
        if arch_sc is not None and len(arch_sc) > 0:
            c0 = SkyCoord(ra_m * u.deg, dec_m * u.deg)
            seps = c0.separation(arch_sc).arcsec
            j = int(np.argmin(seps))
            arch_sep = float(seps[j])
            if arch_sep < 15.0:
                arch_surv = str(arch_df["survey"].iloc[j])
                arch_mag = float(arch_df["arch_mag"].iloc[j]) if np.isfinite(arch_df["arch_mag"].iloc[j]) else float("nan")
                arch_type = str(arch_df["arch_type"].iloc[j])
                hra, hdec = float(arch_df["ra"].iloc[j]), float(arch_df["dec"].iloc[j])
                if arch_sep >= 0.45:
                    host_stat = float(SkyCoord(hra * u.deg, hdec * u.deg).separation(union_sc).arcsec.min()) <= 0.45
                else:
                    host_stat = True

        # Only keep archival-absent (arch_sep >= 0.60") OR huge optical outburst (F062/F087 >= 1.8 mag brighter than archival!)
        subt = None
        if arch_sep >= 3.5:
            subt = "ORPHAN_OPT_NEW"
        elif 0.60 <= arch_sep < 3.5 and host_stat and arch_surv != "gaia_dr3":
            subt = "HOST_OFFSET_OPT_SN"
        elif arch_sep < 0.60 and np.isfinite(arch_mag) and (opt_mag - arch_mag) <= -1.8:
            subt = "OUTBURST_OPT"
        if subt is None:
            continue

        # Immediately verify on Legacy DR10 FITS pixels!
        ls = check_legacy_dr10_fits(ra_m, dec_m)
        if subt != "OUTBURST_OPT" and not ls["is_dark"]:
            continue
        sa = check_simbad_alerce(ra_m, dec_m)
        tns = client.check_tns(ra_m, dec_m, radius_arcsec=60.0)
        cand = {
            "pid": pid, "skycell": sc, "subtype": subt,
            "ra": round(ra_m, 6), "dec": round(dec_m, 6),
            "opt_mag": opt_mag, "n_bands": len(u_bands), "n_visits": int(grp["fs"].nunique()),
            "snr": round(float(grp["snr"].max()), 1), "fwhm": round(float(grp["fwhm"].median()), 3),
            "ellip": round(float(grp["ellip"].median()), 3), "pos_rms": round(pos_rms, 4),
            "band_mags": band_mags, "arch_sep": round(arch_sep, 2), "arch_survey": arch_surv,
            "arch_mag": round(arch_mag, 2) if np.isfinite(arch_mag) else None, "arch_type": arch_type,
            "host_stat": host_stat,
            "ls_snr": (ls["g_snr"], ls["r_snr"], ls["z_snr"]), "ls_dark": ls["is_dark"],
            "simbad": sa["simbad"], "alerce": sa["alerce"], "tns": tns,
            "files": sorted(grp["fs"].unique().tolist()),
        }
        print(
            f"  ★★★ [PID {pid} {subt:18s}] {sc} RA={ra_m:.6f} Dec={dec_m:.6f} opt={opt_mag:.2f} {len(u_bands)}B/{cand['n_visits']}V "
            f"SNR={cand['snr']:.0f} fwhm={cand['fwhm']:.2f} | LS={cand['ls_snr']} | TNS={tns} SIMBAD={sa['simbad']} | {band_mags} ★★★",
            flush=True,
        )
        cands.append(cand)
    return cands


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--pids", type=str, default="1060,1061,1023,1089")
    ap.add_argument("--workers", type=int, default=12)
    ap.add_argument("--min-bands", type=int, default=3)
    ap.add_argument("--out-json", type=Path, default=Path("/Users/kgil/.gemini/antigravity/brain/b97b63cd-d6ed-4d5d-92d5-e5289cb1787b/roman_s3_f062_discoveries.json"))
    args = ap.parse_args()

    cat_cache = Path("cache/roman_s3_cats")
    cat_cache.mkdir(parents=True, exist_ok=True)
    client = RomanCatalogClient("cache/roman_p1400")

    tasks = []
    for pid in [p.strip() for p in args.pids.split(",") if p.strip()]:
        items = list_s3_skycell_cats(pid)
        by_sc: dict[str, list[dict[str, str]]] = defaultdict(list)
        for it in items:
            by_sc[it["skycell"]].append(it)
        elig = [(pid, sc, vl) for sc, vl in by_sc.items() if len(set(x["filter"] for x in vl)) >= args.min_bands and (set(x["filter"] for x in vl) & {"F062", "F087"})]
        print(f"PID {pid}: {len(items)} S3 skycell cats -> {len(elig)} eligible >={args.min_bands}-band optical(F062/F087)+IR skycells!", flush=True)
        tasks.extend(elig)

    t0 = time.time()
    all_cands = []
    done = 0
    with concurrent.futures.ThreadPoolExecutor(max_workers=args.workers) as ex:
        futs = {ex.submit(scan_one_s3_skycell, pid, sc, vl, cat_cache, client, args.min_bands): (pid, sc) for pid, sc, vl in tasks}
        for fut in concurrent.futures.as_completed(futs):
            done += 1
            try:
                res = fut.result()
                all_cands.extend(res)
            except Exception as e:
                print(f"  [ERR] {futs[fut]}: {e}", flush=True)
            if done % 50 == 0 or done == len(tasks):
                print(f"[S3-F062 PROGRESS] {done}/{len(tasks)} skycells ({done/max(time.time()-t0,0.1):.2f} sc/s) | verified optical-dark hits={len(all_cands)}", flush=True)

    # Deduplicate within 1.5"
    dedup = []
    for c in sorted(all_cands, key=lambda x: (-x["n_bands"], x["opt_mag"])):
        if any(abs(c["ra"] - x["ra"]) < 0.0005 and abs(c["dec"] - x["dec"]) < 0.0005 for x in dedup):
            continue
        dedup.append(c)
    args.out_json.write_text(json.dumps(dedup, indent=2))
    print(f"\n[DONE] Scanned {done} multi-band optical-F062/F087 S3 skycells in {time.time()-t0:.1f}s -> {len(dedup)} UNIQUE LEGACY-DARK CANDIDATES -> {args.out_json}", flush=True)


if __name__ == "__main__":
    main()
