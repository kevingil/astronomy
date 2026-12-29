#!/usr/bin/env python3
"""Visual & Pixel-Level Verification Plate Builder for NASA Roman WFI Program 1400 Candidates.

For the top ranked Roman candidates (`runs/roman_p1400_candidates.json`):
  1. Queries SIMBAD and SkyBoT (moving Solar System objects at exact Roman observation epoch) for novelty vetting.
  2. Downloads calibrated Roman Level-3 `_coadd.asdf` images (`F146` / `F106` / `F129` / `F213`) and archival
     Legacy Survey DR10 RGB cutouts.
  3. Extracts exact 61x61 (~6.7" x 6.7") pixel stamps centered on the candidate using its exact `(x_centroid, y_centroid)`
     in the corresponding Roman L4 `_cat.parquet` (or local affine fit from matched stars when absent in Epoch 1!),
     plus computes direct Roman pixel-difference (`E2 - E1`) and renders clean side-by-side PNG verification plates!
"""

from __future__ import annotations

import argparse
import json
import sys
import warnings
from pathlib import Path
from typing import Any

import asdf
import astropy.units as u
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import requests
from astropy.coordinates import SkyCoord
from astropy.time import Time
from PIL import Image

warnings.filterwarnings("ignore")

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from roman.catalog_client import RomanCatalogClient


def _check_skybot(ra: float, dec: float, iso_time: str, radius_arcsec: float = 30.0) -> str:
    """Query IMCCE SkyBoT cone search at exact Roman observation epoch for known asteroids/TNOs."""
    try:
        jd = Time(iso_time.replace("Z", "")).jd
        r = requests.get(
            "https://ssp.imcce.fr/webservices/skybot/api/conesearch.php",
            params={
                "-ep": f"{jd:.5f}",
                "-ra": f"{ra:.6f}",
                "-dec": f"{dec:.6f}",
                "-rd": f"{radius_arcsec / 3600.0:.5f}",
                "-mime": "text",
                "-output": "basic",
                "-loc": "500",
            },
            timeout=12,
        )
        lines = [ln.strip() for ln in r.text.splitlines() if ln.strip() and not ln.startswith("#")]
        if lines and "No solar system object" not in r.text and "Flag:" not in lines[0]:
            return "; ".join(lines[:2])[:140]
        return "NONE"
    except Exception as e:
        return f"ERR:{str(e)[:40]}"


def _check_simbad(ra: float, dec: float, radius_arcsec: float = 4.0) -> str:
    """Query CDS SIMBAD TAP / script for any known cataloged object within 4 arcsec."""
    try:
        r = requests.get(
            "https://simbad.u-strasbg.fr/simbad/sim-coo",
            params={"Coord": f"{ra:.6f} {dec:+.6f}", "Radius": str(radius_arcsec), "Radius.unit": "arcsec", "output.format": "ASCII"},
            timeout=12,
        )
        for ln in r.text.splitlines():
            if "|" in ln and not ln.startswith("#") and not ln.startswith("-") and "identifier" not in ln.lower():
                parts = [p.strip() for p in ln.split("|")]
                if len(parts) >= 3 and parts[1]:
                    return f"{parts[1]} ({parts[2]})"
        return "NONE"
    except Exception:
        return "TIMEOUT"


def _extract_asdf_array(asdf_path: Path) -> np.ndarray | None:
    """Extract 2D science image array from a Roman L3 `_coadd.asdf` cleanly without requiring roman_datamodels."""
    try:
        with asdf.open(str(asdf_path), lazy_load=True, memmap=True) as af:
            if "roman" in af.tree and "data" in af.tree["roman"]:
                return np.asarray(af.tree["roman"]["data"], dtype=np.float32)
            if "data" in af.tree:
                return np.asarray(af.tree["data"], dtype=np.float32)
    except Exception as exc:
        print(f"  [WARN] Failed reading {asdf_path.name}: {exc}", flush=True)
    return None


def _sky_to_xy_from_parquet(df, ra: float, dec: float) -> tuple[float, float] | None:
    """Map (ra, dec) to exact (x, y) pixel coords in a Roman L3 coadd via direct match or local affine fit from nearby stars."""
    if df is None or len(df) < 10 or "x_centroid" not in df.columns:
        return None
    ok = np.isfinite(df["ra"]) & np.isfinite(df["dec"]) & np.isfinite(df["x_centroid"]) & np.isfinite(df["y_centroid"])
    sub = df[ok].reset_index(drop=True)
    sc = SkyCoord(sub["ra"].values * u.deg, sub["dec"].values * u.deg)
    seps = SkyCoord(ra * u.deg, dec * u.deg).separation(sc).arcsec
    j0 = int(np.argmin(seps))
    if seps[j0] < 0.35:
        return float(sub["x_centroid"].iloc[j0]), float(sub["y_centroid"].iloc[j0])
    # Fit local affine (ra, dec) -> (x, y) on nearest 25 reference sources
    near = np.argsort(seps)[: min(25, len(sub))]
    dra = (sub["ra"].values[near] - ra) * np.cos(np.deg2rad(dec)) * 3600.0
    ddec = (sub["dec"].values[near] - dec) * 3600.0
    A = np.column_stack([np.ones(len(near)), dra, ddec])
    cx, _, _, _ = np.linalg.lstsq(A, sub["x_centroid"].values[near], rcond=None)
    cy, _, _, _ = np.linalg.lstsq(A, sub["y_centroid"].values[near], rcond=None)
    return float(cx[0]), float(cy[0])


def _crop_stamp(img: np.ndarray, x: float, y: float, half: int = 32) -> np.ndarray | None:
    H, W = img.shape
    ix, iy = int(round(x)), int(round(y))
    if ix < half or ix >= W - half or iy < half or iy >= H - half:
        return None
    return img[iy - half : iy + half + 1, ix - half : ix + half + 1].copy()


def _asinh_stretch(arr: np.ndarray) -> np.ndarray:
    fin = arr[np.isfinite(arr)]
    if len(fin) < 10:
        return np.zeros_like(arr)
    med = float(np.median(fin))
    mad = float(np.median(np.abs(fin - med))) * 1.4826 + 1e-6
    z = (np.nan_to_num(arr, nan=med) - med) / (3.0 * mad)
    return np.arcsinh(np.clip(z, -2.0, 200.0))


def verify_candidate(cand: dict[str, Any], client: RomanCatalogClient, out_dir: Path) -> dict[str, Any]:
    cid = cand["cand_id"]
    ra, dec = float(cand["ra"]), float(cand["dec"])
    det = json.loads(cand["details_json"]) if isinstance(cand.get("details_json"), str) else cand.get("details", {})
    t_ep = det.get("t_present") or det.get("t_b") or "2026-12-26T00:00:00"
    simbad = _check_simbad(ra, dec)
    skybot = _check_skybot(ra, dec, t_ep) if cand["channel"] == "CH3_MOVER_OR_FAST_TRANSIENT" else "N/A"

    # Fetch archival Legacy Survey DR10 RGB cutout (~16" x 16" -> 64px @ 0.262"/px, match Roman ~7" zoomed)
    ls_jpg = client.fetch_legacy_cutout(ra, dec, cid, size=64, pixscale=0.14)

    # Pick 2 Roman coadd ASDFs to compare!
    fs_list: list[tuple[str, str]] = []
    if cand["channel"] == "CH2_SAME_FILT_VAR":
        fs_list = [(f"Epoch 1 ({det['t_a'][:16]})", det["fs_a"]), (f"Epoch 2 ({det['t_b'][:16]})", det["fs_b"])]
    elif cand["channel"] == "CH3_MOVER_OR_FAST_TRANSIENT":
        fs_list = [(f"Absent ({det['t_absent'][:16]})", det["absent_in"]), (f"Present ({det['t_present'][:16]})", det["present_in"])]
    else:
        vs = det.get("visits", [])
        if len(vs) >= 2:
            fs_list = [(f"Visit 1 ({vs[0].split('_')[-1].upper()})", vs[0]), (f"Visit 2 ({vs[-1].split('_')[-1].upper()})", vs[-1])]
        elif len(vs) == 1:
            fs_list = [(f"Roman ({vs[0].split('_')[-1].upper()})", vs[0])]

    stamps: list[tuple[str, np.ndarray]] = []
    for label, fs in fs_list:
        df = client.fetch_parquet(fs)
        xy = _sky_to_xy_from_parquet(df, ra, dec)
        if xy is None:
            continue
        ap = client.fetch_coadd_asdf(fs)
        if ap is None:
            continue
        img = _extract_asdf_array(ap)
        if img is None:
            continue
        st = _crop_stamp(img, xy[0], xy[1], half=32)
        if st is not None:
            stamps.append((label, st))

    # Build side-by-side verification figure!
    n_panels = 1 + len(stamps) + (1 if len(stamps) == 2 else 0)
    fig, axes = plt.subplots(1, n_panels, figsize=(4.0 * n_panels, 4.3), facecolor="#0b1020")
    if n_panels == 1:
        axes = [axes]
    col_idx = 0

    # Panel 1: Archival Legacy Survey DR10
    ax = axes[col_idx]; col_idx += 1
    if ls_jpg and ls_jpg.exists():
        ax.imshow(Image.open(ls_jpg))
        h_ls, w_ls = Image.open(ls_jpg).size[1], Image.open(ls_jpg).size[0]
        ax.plot(w_ls / 2, h_ls / 2, "+", color="#00ffcc", ms=12, mew=1.5)
    else:
        ax.text(0.5, 0.5, "No LS-DR10", color="white", ha="center", va="center", transform=ax.transAxes)
    ax.set_title("Archival Legacy DR10 (~9\")", color="white", fontsize=10)
    ax.set_xticks([]); ax.set_yticks([])

    for label, st in stamps:
        ax = axes[col_idx]; col_idx += 1
        ax.imshow(_asinh_stretch(st), origin="lower", cmap="magma")
        ax.plot(32, 32, "+", color="#00ffcc", ms=12, mew=1.5)
        ax.set_title(f"{label} (~7.1\")", color="white", fontsize=10)
        ax.set_xticks([]); ax.set_yticks([])

    if len(stamps) == 2:
        ax = axes[col_idx]
        diff = stamps[1][1] - stamps[0][1]
        vlim = max(float(np.nanpercentile(np.abs(diff), 99)), 1e-4)
        ax.imshow(diff, origin="lower", cmap="coolwarm", vmin=-vlim, vmax=vlim)
        ax.plot(32, 32, "+", color="#00ff88", ms=12, mew=1.5)
        ax.set_title("Roman Diff (P2 - P1)", color="white", fontsize=10)
        ax.set_xticks([]); ax.set_yticks([])

    title_str = (
        f"{cid}  |  {cand['channel']} ({cand['subtype']})  |  RA={ra:.5f}, Dec={dec:.5f}\n"
        f"{cand['best_filter']}={cand['best_mag']:.2f}m  SNR={cand['snr']:.1f}  "
        f"Δm={cand.get('delta_mag')}  Δt={cand.get('delta_t_days')}d  |  SIMBAD={simbad}  SkyBoT={skybot}"
    )
    fig.suptitle(title_str, color="#e8f0ff", fontsize=10.5, y=0.98)
    plt.tight_layout(rect=[0, 0, 1, 0.90])
    plate_p = out_dir / f"{cid}_plate.png"
    fig.savefig(plate_p, dpi=130, facecolor="#0b1020")
    plt.close(fig)

    # Quantitative pixel check on center 5x5 of stamp 2 vs stamp 1
    pix_diag = {}
    if len(stamps) == 2:
        c0 = stamps[0][1][29:36, 29:36]
        c1 = stamps[1][1][29:36, 29:36]
        bg0 = float(np.nanmedian(stamps[0][1]))
        bg1 = float(np.nanmedian(stamps[1][1]))
        mad0 = float(np.nanmedian(np.abs(stamps[0][1] - bg0))) * 1.4826 + 1e-6
        mad1 = float(np.nanmedian(np.abs(stamps[1][1] - bg1))) * 1.4826 + 1e-6
        pix_diag = {
            "p1_peak_snr": round(float((np.nanmax(c0) - bg0) / mad0), 1),
            "p2_peak_snr": round(float((np.nanmax(c1) - bg1) / mad1), 1),
            "p1_sum": round(float(np.nansum(c0 - bg0)), 3),
            "p2_sum": round(float(np.nansum(c1 - bg1)), 3),
        }

    return {"cand_id": cid, "simbad": simbad, "skybot": skybot, "plate": str(plate_p), "pix_diag": pix_diag}


def main() -> None:
    ap = argparse.ArgumentParser(description="Verify top Roman Program 1400 candidates with real _coadd.asdf cutouts")
    ap.add_argument("--in-json", type=Path, default=ROOT / "runs" / "roman_p1400_candidates.json")
    ap.add_argument("--cache-dir", type=Path, default=ROOT / "cache" / "roman_p1400")
    ap.add_argument("--out-dir", type=Path, default=ROOT / "runs" / "roman_p1400_plates")
    ap.add_argument("--top-k", type=int, default=8)
    args = ap.parse_args()

    args.out_dir.mkdir(parents=True, exist_ok=True)
    d = json.loads(args.in_json.read_text())
    cands = d.get("top_candidates", [])
    # Pick diverse top candidates across CH1, CH2, CH3!
    chosen: list[dict[str, Any]] = []
    for ch in ("CH1_ARCHIVAL_NEW", "CH2_SAME_FILT_VAR", "CH3_MOVER_OR_FAST_TRANSIENT"):
        sub = [c for c in cands if c["channel"] == ch][: max(2, args.top_k // 3 + 1)]
        chosen.extend(sub)
    chosen = chosen[: args.top_k]

    client = RomanCatalogClient(args.cache_dir)
    results = []
    print(f"=== Visual + Pixel Verification of Top {len(chosen)} Roman Program 1400 Candidates ===", flush=True)
    for c in chosen:
        res = verify_candidate(c, client, args.out_dir)
        results.append({**c, "verification": res})
        print(f"  ✓ {c['cand_id']} ({c['channel']}|{c['subtype']}) | SIMBAD={res['simbad']} | SkyBoT={res['skybot']} | pix={res['pix_diag']} -> {Path(res['plate']).name}", flush=True)

    out_summary = args.out_dir / "verification_summary.json"
    out_summary.write_text(json.dumps(results, indent=2))
    print(f"\nSaved verification summary -> {out_summary}", flush=True)


if __name__ == "__main__":
    main()
