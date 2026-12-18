"""TESSCut fetching, compressed NPZ caching, and CutoutCube I/O."""

from __future__ import annotations

import json
import time
from pathlib import Path
from typing import Any

import numpy as np
from astropy.coordinates import SkyCoord
from astropy.wcs import WCS
from astroquery.mast import Tesscut

from .detectors.base import CutoutCube


def fetch_tesscut_cube(
    ra: float,
    dec: float,
    sector: int,
    cube_id: str,
    size: int = 17,
    cache_dir: Path | None = None,
    meta: dict[str, Any] | None = None,
    retries: int = 3,
) -> CutoutCube | None:
    """Fetch a TESS FFI cutout from MAST TESSCut (or load from compressed .npz cache)."""
    meta = dict(meta or {})
    cache_path = None
    if cache_dir is not None:
        cache_dir.mkdir(parents=True, exist_ok=True)
        cache_path = cache_dir / f"{cube_id}.npz"
        if cache_path.exists():
            return load_cube_npz(cache_path)

    coord = SkyCoord(ra, dec, unit="deg")
    hdul = None
    last_err = None
    for attempt in range(retries):
        try:
            hduls = Tesscut.get_cutouts(coordinates=coord, size=size, sector=sector)
            if hduls:
                hdul = hduls[0]
                break
            return None
        except Exception as exc:
            last_err = exc
            time.sleep(1.5 * (attempt + 1))

    if hdul is None:
        raise RuntimeError(f"TESSCut failed for {cube_id} (ra={ra}, dec={dec}, s={sector}): {last_err}")

    tab = hdul[1].data
    hdr0 = hdul[0].header
    hdr2 = hdul[2].header

    t = np.asarray(tab["TIME"], dtype=np.float64)
    flux = np.asarray(tab["FLUX"], dtype=np.float32)
    flux_err = np.asarray(tab["FLUX_ERR"], dtype=np.float32)
    quality = np.asarray(tab["QUALITY"], dtype=np.int32)

    # Drop frames with NaN timestamps
    valid_t = np.isfinite(t)
    t = t[valid_t]
    flux = flux[valid_t]
    flux_err = flux_err[valid_t]
    quality = quality[valid_t]

    if len(t) < 20:
        return None

    # Estimate cadence in seconds from median dt
    dts = np.diff(t)
    dts = dts[(dts > 0) & (dts < 0.1)]
    cadence_sec = float(np.median(dts) * 86400.0) if len(dts) else 1800.0

    # Target pixel coordinate from aperture WCS
    try:
        wcs = WCS(hdr2)
        tx, ty = wcs.world_to_pixel(coord)
        target_xy = (float(tx), float(ty))
    except Exception:
        target_xy = ((flux.shape[2] - 1) / 2.0, (flux.shape[1] - 1) / 2.0)

    # Store full linear WCS header cards + pointing info (TESSCut uses PC+CDELT!)
    meta["wcs_cards"] = {
        k: str(hdr2[k])
        for k in (
            "CTYPE1", "CTYPE2", "CRPIX1", "CRPIX2", "CRVAL1", "CRVAL2",
            "CDELT1", "CDELT2", "PC1_1", "PC1_2", "PC2_1", "PC2_2",
            "CD1_1", "CD1_2", "CD2_1", "CD2_2",
        )
        if k in hdr2
    }
    meta["t_min"] = float(np.nanmin(t))
    meta["t_max"] = float(np.nanmax(t))

    cube = CutoutCube(
        cube_id=cube_id,
        time=t,
        flux=flux,
        flux_err=flux_err,
        quality=quality,
        target_xy=target_xy,
        ra=float(ra),
        dec=float(dec),
        sector=int(hdr0.get("SECTOR", sector)),
        camera=int(hdr0.get("CAMERA", 0)),
        ccd=int(hdr0.get("CCD", 0)),
        cadence_sec=cadence_sec,
        zp_tess=20.44,
        meta=meta,
    )

    if cache_path is not None:
        save_cube_npz(cube, cache_path)

    hdul.close()
    return cube


def save_cube_npz(cube: CutoutCube, path: Path) -> None:
    """Save a CutoutCube to a compact compressed .npz file."""
    path.parent.mkdir(parents=True, exist_ok=True)
    header_json = json.dumps(
        {
            "cube_id": cube.cube_id,
            "target_xy": list(cube.target_xy),
            "ra": cube.ra,
            "dec": cube.dec,
            "sector": cube.sector,
            "camera": cube.camera,
            "ccd": cube.ccd,
            "cadence_sec": cube.cadence_sec,
            "zp_tess": cube.zp_tess,
            "meta": cube.meta,
        }
    )
    payload = {
        "time": cube.time,
        "flux": cube.flux.astype(np.float32),
        "flux_err": cube.flux_err.astype(np.float32),
        "quality": cube.quality.astype(np.int32),
        "header_json": np.array(header_json),
    }
    if cube.ref_flux is not None:
        payload["ref_flux"] = np.asarray(cube.ref_flux, dtype=np.float32)
    np.savez_compressed(path, **payload)


def load_cube_npz(path: Path) -> CutoutCube:
    """Load a CutoutCube from a compressed .npz file."""
    with np.load(path, allow_pickle=False) as d:
        hdr = json.loads(str(d["header_json"]))
        ref_flux = d["ref_flux"] if "ref_flux" in d else None
        return CutoutCube(
            cube_id=hdr["cube_id"],
            time=d["time"],
            flux=d["flux"],
            flux_err=d["flux_err"],
            quality=d["quality"],
            target_xy=(float(hdr["target_xy"][0]), float(hdr["target_xy"][1])),
            ra=float(hdr["ra"]),
            dec=float(hdr["dec"]),
            sector=int(hdr["sector"]),
            camera=int(hdr["camera"]),
            ccd=int(hdr["ccd"]),
            cadence_sec=float(hdr["cadence_sec"]),
            zp_tess=float(hdr.get("zp_tess", 20.44)),
            meta=hdr.get("meta", {}),
            ref_flux=ref_flux,
        )


def pixel_to_sky(cube: CutoutCube, x: float, y: float) -> tuple[float, float]:
    """Convert 0-indexed cutout pixel (x, y) to (ra_deg, dec_deg) using saved TESSCut WCS."""
    cards = cube.meta.get("wcs_cards") or {}
    if not cards or not any(k in cards for k in ("PC1_1", "CD1_1")):
        return float(cube.ra), float(cube.dec)
    from astropy.io import fits

    hdr = fits.Header()
    for k, v in cards.items():
        if k in ("CTYPE1", "CTYPE2"):
            hdr[k] = str(v)
        else:
            try:
                hdr[k] = float(v)
            except ValueError:
                hdr[k] = str(v)
    w = WCS(hdr)
    sc = w.pixel_to_world(float(x), float(y))
    return float(sc.ra.deg), float(sc.dec.deg)

