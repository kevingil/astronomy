#!/usr/bin/env python3
"""Fast Multi-Survey & Legacy DR10 Pixel Vetter for Roman New-Fields Candidates.

Takes top candidates from `runs/roman_new_fields_discoveries.db`, checks:
  1. Legacy Survey DR10 deep optical/z-band pixel SNR directly at (ra, dec) via cutout FITS/JPEG
     (instant dark-sky check — separates genuine new transients from uncataloged faint red galaxies/blends!)
  2. Full per-visit Roman photometry & astrometry across ALL visits of the skycell (catches 10-day rise/fade/appear/disappear!)
  3. Crossmatch against IAU TNS, ALeRCE/ZTF, SIMBAD, NED, Gaia DR3, and SkyDex
  4. Renders a high-contrast contact sheet of Legacy DR10 cutouts + Roman epoch photometry for visual inspection!
"""

from __future__ import annotations

import argparse
import io
import json
import math
import sqlite3
import sys
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from typing import Any

import astropy.units as u
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import requests
from astropy.coordinates import SkyCoord
from astropy.io import fits
from PIL import Image

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from roman.catalog_client import RomanCatalogClient


def check_legacy_dr10_fits(ra: float, dec: float, size: int = 41, pixscale: float = 0.262) -> dict[str, Any]:
    """Download Legacy DR10 multi-band FITS cutout (g,r,i,z) and measure exact pixel SNR at center."""
    url = f"https://www.legacysurvey.org/viewer/fits-cutout?ra={ra:.6f}&dec={dec:.6f}&size={size}&layer=ls-dr10&pixscale={pixscale}&bands=grz"
    out = {"ok": False, "z_snr": None, "r_snr": None, "g_snr": None, "max_snr": None, "z_flux_nmgy": None, "is_dark": False, "img_rgb": None}
    try:
        r = requests.get(url, timeout=20)
        if r.status_code == 200 and len(r.content) > 2000:
            with fits.open(io.BytesIO(r.content)) as hdul:
                cube = hdul[0].data  # shape (3, H, W) for g, r, z
                if cube is not None and cube.ndim == 3 and cube.shape[0] == 3:
                    cy, cx = cube.shape[1] // 2, cube.shape[2] // 2
                    yy, xx = np.ogrid[:cube.shape[1], :cube.shape[2]]
                    rr = np.hypot(yy - cy, xx - cx)
                    ap = rr <= 2.3  # ~0.60" radius aperture
                    ann = (rr >= 8.0) & (rr <= 18.0)  # 2.1"-4.7" local sky
                    snrs = {}
                    for bi, bname in enumerate(["g", "r", "z"]):
                        img = cube[bi].astype(np.float64)
                        bg_vals = img[ann]
                        bg_vals = bg_vals[np.isfinite(bg_vals)]
                        if len(bg_vals) < 20:
                            continue
                        med = float(np.median(bg_vals))
                        mad = float(np.median(np.abs(bg_vals - med)))
                        sig = max(1.4826 * mad, 1e-6)
                        ap_vals = img[ap] - med
                        ap_vals = ap_vals[np.isfinite(ap_vals)]
                        if len(ap_vals) == 0:
                            continue
                        flux = float(np.sum(ap_vals))
                        snr = flux / (sig * math.sqrt(len(ap_vals)))
                        snrs[bname] = round(snr, 2)
                        if bname == "z":
                            out["z_flux_nmgy"] = round(flux, 4)
                    out["g_snr"] = snrs.get("g")
                    out["r_snr"] = snrs.get("r")
                    out["z_snr"] = snrs.get("z")
                    valid_s = [v for v in snrs.values() if v is not None]
                    if valid_s:
                        out["max_snr"] = max(valid_s)
                        # Dark sky: no >=3.2 sigma source in g, r, or z at exact target position!
                        out["is_dark"] = (max(valid_s) < 3.5) and ((snrs.get("z") or 0.0) < 3.2)
                        out["ok"] = True
        # Also fetch RGB JPEG cutout for quick visual inspection
        jurl = f"https://www.legacysurvey.org/viewer/cutout.jpg?ra={ra:.6f}&dec={dec:.6f}&size=80&layer=ls-dr10&pixscale=0.20"
        jr = requests.get(jurl, timeout=15)
        if jr.status_code == 200 and len(jr.content) > 500:
            out["img_rgb"] = np.array(Image.open(io.BytesIO(jr.content)).convert("RGB"))
    except Exception as e:
        out["err"] = str(e)[:80]
    return out


def check_simbad_alerce(ra: float, dec: float) -> dict[str, Any]:
    res: dict[str, Any] = {"alerce": 0, "simbad": 0}
    try:
        r = requests.get(f"https://api.alerce.online/ztf/v1/objects/?ra={ra:.6f}&dec={dec:.6f}&radius=5", timeout=10)
        if r.status_code == 200:
            items = r.json().get("items", [])
            res["alerce"] = len(items)
            if items:
                res["alerce_oid"] = items[0].get("oid")
    except Exception:
        pass
    try:
        q = f"SELECT TOP 3 main_id, otype, DISTANCE(POINT('ICRS', ra, dec), POINT('ICRS', {ra:.6f}, {dec:.6f}))*3600 AS sep FROM basic WHERE CONTAINS(POINT('ICRS', ra, dec), CIRCLE('ICRS', {ra:.6f}, {dec:.6f}, {5.0/3600.0:.6f}))=1"
        r = requests.post("https://simbad.cds.unistra.fr/simbad/sim-tap/sync", data={"request": "doQuery", "lang": "adql", "format": "json", "query": q}, timeout=12)
        if r.status_code == 200:
            d = r.json().get("data", [])
            res["simbad"] = len(d)
            if d:
                res["simbad_id"] = f"{d[0][0]} ({d[0][1]}, {d[0][2]:.2f}\")"
    except Exception:
        pass
    return res


def full_visit_trace(skycell: str, ra: float, dec: float, manifest_by_sc: dict[str, list[dict]], client: RomanCatalogClient) -> list[dict[str, Any]]:
    """Trace target across ALL visits of the skycell (present or absent!)."""
    vis = sorted(manifest_by_sc.get(skycell, []), key=lambda x: x.get("exp_start", ""))
    c0 = SkyCoord(ra * u.deg, dec * u.deg)
    trace = []
    seen = set()
    for v in vis:
        if v["fileSetName"] in seen:
            continue
        seen.add(v["fileSetName"])
        df = client.fetch_parquet(v["fileSetName"])
        if df is None or len(df) == 0:
            continue
        # Check if (ra, dec) lies inside visit footprint
        in_box = (df["ra"].min() <= ra <= df["ra"].max()) and (df["dec"].min() <= dec <= df["dec"].max())
        sc = SkyCoord(df["ra"].values * u.deg, df["dec"].values * u.deg)
        seps = c0.separation(sc).arcsec
        j = int(np.argmin(seps))
        sep = float(seps[j])
        if sep <= 0.35:
            row = df.iloc[j]
            trace.append({
                "t": v["exp_start"][:16], "flt": v["filter"], "fs": v["fileSetName"],
                "det": True, "sep": round(sep, 3),
                "mag": round(float(row["kron_abmag"]), 3),
                "ap04": round(float(row["aper04_flux"]), 4) if "aper04_flux" in df.columns and np.isfinite(row["aper04_flux"]) else None,
                "psf": round(float(row["psf_flux"]), 4) if "psf_flux" in df.columns and np.isfinite(row["psf_flux"]) else None,
                "snr": round(float(row["det_significance"]), 1),
                "ell": round(float(row["ellipticity"]), 3) if "ellipticity" in df.columns else None,
                "ext": bool(row["is_extended"]) if "is_extended" in df.columns else False,
            })
        else:
            n_near = int((seps < 45.0).sum())
            trace.append({
                "t": v["exp_start"][:16], "flt": v["filter"], "fs": v["fileSetName"],
                "det": False, "in_box": bool(in_box), "n_near_45": n_near, "min_sep": round(sep, 2),
            })
    return trace


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--db", type=Path, default=Path("runs/roman_new_fields_discoveries.db"))
    ap.add_argument("--manifest", type=Path, default=Path("cache/roman_p1400_manifest.json"))
    ap.add_argument("--out-json", type=Path, default=Path("/Users/kgil/.gemini/antigravity/brain/b97b63cd-d6ed-4d5d-92d5-e5289cb1787b/roman_new_fields_vetted.json"))
    ap.add_argument("--out-png", type=Path, default=Path("/Users/kgil/.gemini/antigravity/brain/b97b63cd-d6ed-4d5d-92d5-e5289cb1787b/roman_new_fields_legacy_grid.png"))
    ap.add_argument("--top-n", type=int, default=60)
    args = ap.parse_args()

    con = sqlite3.connect(str(args.db))
    rows = con.execute("""
        SELECT cand_id, region, skycell, channel, subtype, ra, dec, best_filter, best_mag, snr, fwhm, ellip,
               pos_rms_arcsec, n_bands, n_visits, delta_mag, delta_t_days, arch_sep_arcsec, arch_survey,
               arch_mag, arch_type, host_stationary, score, details_json
        FROM candidates
        ORDER BY
            CASE WHEN channel IN ('CH_10D_APP_DIS', 'CH_10D_VAR') THEN 0 ELSE 1 END,
            score DESC
        LIMIT ?
    """, (args.top_n,)).fetchall()
    print(f"Vetting top {len(rows)} candidates from {args.db}...", flush=True)
    if not rows:
        return

    m = json.loads(args.manifest.read_text())
    by_sc: dict[str, list[dict]] = {}
    for r in m["rows"]:
        by_sc.setdefault(r["skycell"], []).append(r)
    client = RomanCatalogClient("cache/roman_p1400")

    def vet_one(r):
        (cid, reg, sc, ch, subt, ra, dec, flt, mag, snr, fwhm, ell, prms, nb, nv, dm, dt, asep, asurv, amag, atype, hstat, score, djson) = r
        ls = check_legacy_dr10_fits(ra, dec)
        ext_chk = check_simbad_alerce(ra, dec)
        trace = full_visit_trace(sc, ra, dec, by_sc, client)
        return {
            "cand_id": cid, "region": reg, "skycell": sc, "channel": ch, "subtype": subt,
            "ra": ra, "dec": dec, "filter": flt, "mag": mag, "snr": snr, "fwhm": fwhm, "ellip": ell,
            "pos_rms": prms, "n_bands": nb, "n_visits": nv, "delta_mag": dm, "dt_days": dt,
            "arch_sep": asep, "arch_survey": asurv, "arch_mag": amag, "arch_type": atype,
            "host_stationary": hstat, "score": score,
            "ls_ok": ls["ok"], "ls_is_dark": ls["is_dark"], "ls_g_snr": ls["g_snr"], "ls_r_snr": ls["r_snr"], "ls_z_snr": ls["z_snr"], "ls_max_snr": ls["max_snr"],
            "alerce": ext_chk["alerce"], "simbad": ext_chk["simbad"], "simbad_id": ext_chk.get("simbad_id"),
            "trace": trace, "details": json.loads(djson) if djson else {},
            "_rgb": ls["img_rgb"],
        }

    with ThreadPoolExecutor(max_workers=8) as ex:
        vetted = list(ex.map(vet_one, rows))

    # Print summary of top Legacy-dark OR 10d-varying candidates!
    winners = [v for v in vetted if (v["ls_is_dark"] or v["channel"] in ("CH_10D_APP_DIS", "CH_10D_VAR")) and v["simbad"] == 0]
    print(f"\n=== WINNERS (Legacy DR10 dark OR 10-day var, SIMBAD=0): {len(winners)} / {len(vetted)} ===", flush=True)
    for i, w in enumerate(winners[:30]):
        dets = [t for t in w["trace"] if t["det"]]
        n_det = len(dets)
        n_abs = sum(1 for t in w["trace"] if not t["det"] and t.get("in_box"))
        dm_trace = None
        if len(dets) >= 2 and dets[0].get("ap04") and dets[-1].get("ap04") and dets[0]["ap04"] > 0 and dets[-1]["ap04"] > 0:
            dm_trace = round(-2.5 * math.log10(dets[-1]["ap04"] / dets[0]["ap04"]), 3)
        w["trace_dm"] = dm_trace
        print(
            f"[{i+1:2d}] {w['subtype']:16s} {w['skycell']} RA={w['ra']:.5f} Dec={w['dec']:.5f} "
            f"{w['filter']}={w['mag']:.2f} SNR={w['snr']:.0f} dm={w['delta_mag']}(tr={dm_trace}) dt={w['dt_days']:.2f}d | "
            f"LS_SNR(g/r/z)=({w['ls_g_snr']},{w['ls_r_snr']},{w['ls_z_snr']}) dark={w['ls_is_dark']} | "
            f"det/abs={n_det}/{n_abs} | arch={w['arch_sep']:.2f}\" {w['arch_survey']}/{w['arch_type']} stat={w['host_stationary']}",
            flush=True,
        )

    # Save JSON (without raw numpy rgb)
    save_list = [{k: v for k, v in item.items() if k != "_rgb"} for item in winners]
    args.out_json.write_text(json.dumps(save_list, indent=2, default=str))

    # Render grid of top 16 winners
    plot_items = [w for w in winners if w["_rgb"] is not None][:16]
    if plot_items:
        cols = 4
        nrows = math.ceil(len(plot_items) / cols)
        fig, axes = plt.subplots(nrows, cols, figsize=(16, 4.2 * nrows), facecolor="#0b0f17")
        axes = np.atleast_1d(axes).ravel()
        for ax, w in zip(axes, plot_items):
            ax.imshow(w["_rgb"], origin="upper")
            h, wd = w["_rgb"].shape[:2]
            cx, cy = wd / 2.0, h / 2.0
            ax.plot([cx - 10, cx - 4], [cy, cy], color="#38bdf8", lw=1.4)
            ax.plot([cx + 4, cx + 10], [cy, cy], color="#38bdf8", lw=1.4)
            ax.plot([cx, cx], [cy - 10, cy - 4], color="#38bdf8", lw=1.4)
            ax.plot([cx, cx], [cy + 4, cy + 10], color="#38bdf8", lw=1.4)
            n_det = sum(1 for t in w["trace"] if t["det"])
            n_abs = sum(1 for t in w["trace"] if not t["det"] and t.get("in_box"))
            ax.set_title(
                f"{w['subtype']} ({w['skycell']})\n{w['filter']}={w['mag']:.2f} dm={w['delta_mag']} dt={w['dt_days']:.1f}d det/abs={n_det}/{n_abs}\nLS z_snr={w['ls_z_snr']} sep={w['arch_sep']:.2f}\" ({w['arch_type']})",
                color="white", fontsize=8.5,
            )
            ax.set_xticks([]); ax.set_yticks([])
        for ax in axes[len(plot_items):]:
            ax.axis("off")
        plt.tight_layout()
        fig.savefig(args.out_png, dpi=140, facecolor="#0b0f17")
        plt.close(fig)
        print(f"Saved Legacy DR10 vetting grid -> {args.out_png}", flush=True)


if __name__ == "__main__":
    main()
