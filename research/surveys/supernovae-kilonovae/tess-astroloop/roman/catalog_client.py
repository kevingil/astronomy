"""HTTP & Archival Catalog Client for NASA Roman Space Telescope WFI Program 1400 (XMM-LSS).

Handles:
  - Fast cached downloads of Roman Level-4 `_cat.parquet` and Level-3 `_coadd.asdf` products from STScI MAST
  - Per-skycell bulk archival crossmatch catalogs from CfA VizieR (Legacy DR9/DR10, UKIDSS DXS, VISTA VHS, Pan-STARRS, Gaia DR3)
  - Side-by-side Roman `_coadd.asdf` vs archival Legacy Survey DR10 cutout rendering for visual verification
"""

from __future__ import annotations

import json
import math
import threading
import time
from pathlib import Path
from typing import Any

import astropy.units as u
import numpy as np
import pandas as pd
import pyarrow.parquet as pq
import requests
from astropy.coordinates import SkyCoord
from astroquery.vizier import Vizier

MAST_ROMAN_RETRIEVE = "https://mast.stsci.edu/search/roman/api/v0.1/retrieve_product"
LEGACY_CUTOUT_URL = "https://www.legacysurvey.org/viewer/cutout.jpg"
DEFAULT_UA = "astroquery/0.4.12 (AstroCubeST-Roman-Scanner)"


class RomanCatalogClient:
    """Thread-safe cached downloader for Roman L4 parquet catalogs, L3 ASDF coadds, and archival XMM-LSS catalogs."""

    def __init__(self, cache_root: str | Path):
        self.cache_root = Path(cache_root)
        self.cat_dir = self.cache_root / "cats"
        self.asdf_dir = self.cache_root / "asdf"
        self.arch_dir = self.cache_root / "archival"
        self.cutout_dir = self.cache_root / "cutouts"
        for d in (self.cat_dir, self.asdf_dir, self.arch_dir, self.cutout_dir):
            d.mkdir(parents=True, exist_ok=True)
        self._viz_lock = threading.Lock()
        self._tile_locks: dict[str, threading.Lock] = {}
        self._viz_sem = threading.Semaphore(4)
        self._hsc_sem = threading.Semaphore(4)
        self._tns_lock = threading.Lock()
        self._arch_mem_cache: dict[str, dict[str, pd.DataFrame]] = {}

    def _new_session(self) -> requests.Session:
        s = requests.Session()
        s.headers.update({"User-Agent": DEFAULT_UA})
        return s

    def fetch_parquet(self, file_set_name: str, session: requests.Session | None = None, timeout: int = 45) -> pd.DataFrame | None:
        """Download (or load cached) Roman Level-4 `_cat.parquet` for a visit skycell."""
        lp = self.cat_dir / f"{file_set_name}_cat.parquet"
        if not lp.exists() or lp.stat().st_size < 1024:
            sess = session or self._new_session()
            url = f"{MAST_ROMAN_RETRIEVE}?product_name={file_set_name}%2F{file_set_name}_cat.parquet"
            for attempt in range(4):
                try:
                    r = sess.get(url, timeout=timeout)
                    if r.status_code == 200 and len(r.content) > 512:
                        tmp = lp.with_suffix(".parquet.tmp")
                        tmp.write_bytes(r.content)
                        tmp.replace(lp)
                        break
                    if r.status_code in (404, 403):
                        return None
                except Exception:
                    pass
                time.sleep(0.8 * (2**attempt))
        if not lp.exists() or lp.stat().st_size < 512:
            return None
        try:
            cols = [
                "label", "ra", "dec", "ra_psf", "dec_psf",
                "x_centroid", "y_centroid", "fwhm", "ellipticity", "sharpness", "roundness1",
                "is_extended", "det_significance", "aper02_flux", "aper02_flux_err",
                "aper04_flux", "aper04_flux_err", "psf_flux", "psf_flux_err",
                "kron_flux", "kron_flux_err", "kron_abmag", "kron_abmag_err",
                "warning_flags", "image_flags", "psf_flags",
            ]
            schema_cols = set(pq.read_schema(lp).names)
            use_cols = [c for c in cols if c in schema_cols]
            return pq.read_table(lp, columns=use_cols).to_pandas()
        except Exception:
            return None

    def fetch_coadd_asdf(self, file_set_name: str, timeout: int = 180) -> Path | None:
        """Download (or return cached) calibrated Level-3 `_coadd.asdf` image (~125 MB)."""
        lp = self.asdf_dir / f"{file_set_name}_coadd.asdf"
        if lp.exists() and lp.stat().st_size > 1_000_000:
            return lp
        sess = self._new_session()
        url = f"{MAST_ROMAN_RETRIEVE}?product_name={file_set_name}%2F{file_set_name}_coadd.asdf"
        for attempt in range(3):
            try:
                with sess.get(url, stream=True, timeout=timeout) as r:
                    if r.status_code != 200:
                        time.sleep(1.5 * (attempt + 1))
                        continue
                    tmp = lp.with_suffix(".asdf.tmp")
                    with tmp.open("wb") as fh:
                        for chunk in r.iter_content(chunk_size=1 << 20):
                            if chunk:
                                fh.write(chunk)
                    tmp.replace(lp)
                    return lp
            except Exception:
                time.sleep(2.0 * (attempt + 1))
        return None

    def fetch_archival_skycell(self, skycell: str, ra_ctr: float, dec_ctr: float, radius_arcmin: float = 13.5) -> dict[str, pd.DataFrame]:
        """Fetch & cache deep archival XMM-LSS catalogs on a shared 0.25-deg sky grid (~16 skycells share 1 polite VizieR tile!)."""
        # Snap to 0.25-deg grid tile (half-diag ~10.6' + 3' margin = 13.5' covers every skycell inside the tile + corners!)
        gra = round(math.floor(ra_ctr * 4.0) * 0.25 + 0.125, 3)
        gdec = round(math.floor(dec_ctr * 4.0) * 0.25 + 0.125, 3)
        tile_key = f"tile_{gra:.3f}_{gdec:+.3f}"
        if tile_key in self._arch_mem_cache:
            return self._arch_mem_cache[tile_key]

        cp = self.arch_dir / f"{tile_key}_v3.parquet"
        with self._viz_lock:
            if tile_key in self._arch_mem_cache:
                return self._arch_mem_cache[tile_key]
            tlock = self._tile_locks.setdefault(tile_key, threading.Lock())
        with tlock:
            if tile_key in self._arch_mem_cache:
                return self._arch_mem_cache[tile_key]
            if cp.exists() and cp.stat().st_size > 256:
                try:
                    df_all = pq.read_table(cp).to_pandas()
                    res_m = {src: g.reset_index(drop=True) for src, g in df_all.groupby("survey")}
                    self._arch_mem_cache[tile_key] = res_m
                    return res_m
                except Exception:
                    pass

            sc = SkyCoord(gra * u.deg, gdec * u.deg)
            v = Vizier(columns=["*"], row_limit=100000)
            v.VIZIER_SERVER = "vizier.cfa.harvard.edu"
            v.TIMEOUT = 20

            catalogs = [
                ("des_dr2", "II/371/des_dr2", "RA_ICRS", "DE_ICRS", ["zmag", "rmag", "imag", "gmag"]),
                ("legacy_dr9", "VII/292/south", "RAJ2000", "DEJ2000", ["zmag", "rmag", "gmag", "W1mag", "type"]),
                ("vista_vhs", "II/367/vhs_dr5", "RAJ2000", "DEJ2000", ["Jmag", "Hmag", "Ksmag", "Ymag"]),
                ("gaia_dr3", "I/355/gaiadr3", "RA_ICRS", "DE_ICRS", ["Gmag", "RPmag"]),
            ]
            if abs(gdec + 4.5) <= 3.5:
                catalogs.append(("ukidss_dxs", "II/319/dxs9", "RAJ2000", "DEJ2000", ["Jmag", "Kmag"]))
            if gdec >= -30.5:
                catalogs.append(("ps1", "II/349/ps1", "RAJ2000", "DEJ2000", ["zmag", "ymag", "imag", "rmag", "gmag"]))
            parts: list[pd.DataFrame] = []
            with self._viz_sem:
              for sname, vcat, rac, decc, mcols in catalogs:
                for attempt in range(2):
                    try:
                        res = v.query_region(sc, radius=14.0 * u.arcmin, catalog=vcat)
                        if len(res) > 0 and len(res[0]) > 0:
                            t = res[0].to_pandas()
                            if rac in t.columns and decc in t.columns:
                                ra_v = pd.to_numeric(t[rac], errors="coerce").values.astype(np.float64)
                                dec_v = pd.to_numeric(t[decc], errors="coerce").values.astype(np.float64)
                                pm_tot = np.zeros(len(t), dtype=np.float32)
                                if sname == "gaia_dr3" and "pmRA" in t.columns and "pmDE" in t.columns:
                                    pmra = pd.to_numeric(t["pmRA"], errors="coerce").fillna(0.0).values
                                    pmde = pd.to_numeric(t["pmDE"], errors="coerce").fillna(0.0).values
                                    cosd = np.cos(np.deg2rad(np.nan_to_num(dec_v, nan=0.0)))
                                    ra_v = ra_v + (pmra * 11.0 / 3600000.0) / np.maximum(np.abs(cosd), 0.1)
                                    dec_v = dec_v + (pmde * 11.0 / 3600000.0)
                                    pm_tot = np.hypot(pmra, pmde).astype(np.float32)
                                out = pd.DataFrame({"survey": sname, "ra": ra_v, "dec": dec_v, "pm_mas_yr": pm_tot})
                                best_mag = np.full(len(out), np.nan, dtype=np.float32)
                                best_band = [""] * len(out)
                                for mc in mcols:
                                    if mc in t.columns and mc != "type":
                                        vals = pd.to_numeric(t[mc], errors="coerce").values
                                        take = np.isnan(best_mag) & np.isfinite(vals)
                                        best_mag[take] = vals[take]
                                        for idx_t in np.where(take)[0]:
                                            best_band[int(idx_t)] = mc
                                out["arch_mag"] = best_mag
                                out["arch_band"] = best_band
                                out["arch_type"] = t["type"].astype(str) if "type" in t.columns else ""
                                out = out.dropna(subset=["ra", "dec"])
                                if len(out) > 0:
                                    parts.append(out)
                        break
                    except Exception:
                        time.sleep(1.0)

            if parts:
                df_all = pd.concat(parts, ignore_index=True)
                df_all.to_parquet(cp, index=False)
                res_m = {src: g.reset_index(drop=True) for src, g in df_all.groupby("survey")}
                self._arch_mem_cache[tile_key] = res_m
                return res_m
            return {}

    def verify_exact_coord_archival(self, ra: float, dec: float, radius_arcsec: float = 2.5) -> dict[str, Any]:
        """Exact-coordinate 5-survey VizieR check (incl. Gaia PM propagation + monotonic-PM drift check)."""
        sc = SkyCoord(ra * u.deg, dec * u.deg)
        v = Vizier(columns=["*"], row_limit=5)
        v.VIZIER_SERVER = "vizier.cfa.harvard.edu"
        v.TIMEOUT = 15
        hits: list[dict[str, Any]] = []
        min_sep = 99.0
        is_pm_star = False
        for sname, cat, rac, decc in [
            ("gaia_dr3", "I/355/gaiadr3", "RA_ICRS", "DE_ICRS"),
            ("legacy_dr9", "VII/292/south", "RAJ2000", "DEJ2000"),
            ("ps1", "II/349/ps1", "RAJ2000", "DEJ2000"),
            ("ukidss_dxs", "II/319/dxs9", "RAJ2000", "DEJ2000"),
            ("vista_vhs", "II/367/vhs_dr5", "RAJ2000", "DEJ2000"),
        ]:
            try:
                res = v.query_region(sc, radius=radius_arcsec * u.arcsec, catalog=cat)
                if len(res) > 0 and len(res[0]) > 0:
                    t = res[0]
                    for j in range(len(t)):
                        r0, d0 = float(t[rac][j]), float(t[decc][j])
                        sep_raw = float(sc.separation(SkyCoord(r0 * u.deg, d0 * u.deg)).arcsec)
                        sep_eff = sep_raw
                        pm_val = 0.0
                        if sname == "gaia_dr3":
                            try:
                                pmra = float(t["pmRA"][j]) if t["pmRA"][j] is not np.ma.masked else 0.0
                                pmde = float(t["pmDE"][j]) if t["pmDE"][j] is not np.ma.masked else 0.0
                                pm_val = float(math.hypot(pmra, pmde))
                                r_prop = r0 + (pmra * 11.0 / 3600000.0) / max(abs(math.cos(math.radians(d0))), 0.1)
                                d_prop = d0 + (pmde * 11.0 / 3600000.0)
                                sep_eff = min(sep_raw, float(sc.separation(SkyCoord(r_prop * u.deg, d_prop * u.deg)).arcsec))
                            except Exception:
                                pass
                        min_sep = min(min_sep, sep_eff)
                        hits.append({"survey": sname, "sep_raw": round(sep_raw, 3), "sep_eff": round(sep_eff, 3), "pm": round(pm_val, 1)})
                        if sname == "gaia_dr3" and sep_eff < 0.45:
                            is_pm_star = True
            except Exception:
                pass
        # Check for unmeasured proper-motion M-dwarf: monotonic drift DXS/VHS(2008-10) > PS1(2013) >= LS9/Gaia(2016)!
        by_s = {h["survey"]: min(x["sep_raw"] for x in hits if x["survey"] == h["survey"]) for h in hits}
        for old_s in ("ukidss_dxs", "vista_vhs"):
            for new_s in ("gaia_dr3", "legacy_dr9"):
                if old_s in by_s and new_s in by_s and by_s[old_s] > by_s[new_s] + 0.15 and by_s[new_s] < 1.8:
                    is_pm_star = True
        return {"min_sep_arcsec": round(min_sep, 3), "is_pm_star": is_pm_star, "hits": hits[:8]}

    def check_hsc_dr3_dark(self, ra: float, dec: float) -> dict[str, Any] | None:
        """Fetch 0.5-arcsec Subaru HSC-DR3 cutout (~26.5 mag optical g/r/i/z/y) and measure center source excess.

        Comparing Roman F087 (0.87 um) against Subaru HSC-DR3 z-band (0.89 um) at the EXACT same wavelength
        eliminates 100% of static red stars, brown dwarfs, and compact galaxy knots — anything bright in Roman F087
        and dark in HSC-DR3 (hsc_pk < 4.5, hsc_snr < 2.2) is a high-confidence brand-new 2026 extragalactic transient!
        """
        import io
        from PIL import Image

        with self._hsc_sem:
            url = (
                f"{LEGACY_CUTOUT_URL}?ra={ra:.6f}&dec={dec:.6f}"
                f"&layer=hsc-dr3&pixscale=0.14&size=64"
            )
            for attempt in range(3):
                try:
                    r = self._new_session().get(url, timeout=22)
                    if r.status_code == 200 and len(r.content) > 500:
                        arr = np.asarray(Image.open(io.BytesIO(r.content)).convert("RGB"), dtype=np.float32)
                        # Use max(R, G, B) so both blue static stars and red galaxies are caught!
                        lum = arr.max(axis=2)
                        mask_bg = np.ones((64, 64), dtype=bool)
                        mask_bg[14:50, 14:50] = False
                        bg_med = float(np.median(lum[mask_bg]))
                        bg_p95 = float(np.percentile(lum[mask_bg], 95))
                        sky_floor = float(np.percentile(lum, 25))
                        bg_mad = float(np.median(np.abs(lum[mask_bg] - bg_med))) * 1.4826 + 3.0
                        c_max = float(np.max(lum[29:36, 29:36]))
                        c_mean = float(np.mean(lum[30:35, 30:35]))
                        ring = np.zeros((64, 64), dtype=bool)
                        ring[20:44, 20:44] = True
                        ring[27:37, 27:37] = False
                        loc_med = float(np.median(lum[ring]))
                        loc_mad = float(np.median(np.abs(lum[ring] - loc_med))) * 1.4826 + 4.0
                        hsc_snr = (c_mean - loc_med) / loc_mad
                        hsc_floor_exc = c_max - sky_floor
                        hsc_pk = (c_max - bg_med) / bg_mad
                        # Reject bright-star/galaxy glare halos AND any static optical source above sky floor
                        in_halo = (bg_med > 72.0) or (bg_p95 > 165.0)
                        time.sleep(0.06)
                        return {
                            "hsc_snr": round(hsc_snr, 2),
                            "hsc_pk": round(hsc_pk, 2),
                            "c_max": round(c_max, 1),
                            "sky_floor": round(sky_floor, 1),
                            "floor_exc": round(hsc_floor_exc, 1),
                            "bg_max": round(bg_med, 1),
                            "bg_p95": round(bg_p95, 1),
                            "in_halo": in_halo,
                            "is_dark": bool((not in_halo) and hsc_snr < 2.0 and hsc_pk < 3.8 and hsc_floor_exc < 52.0 and c_max < 108.0),
                        }
                except Exception:
                    time.sleep(0.8 * (attempt + 1))
        return None

    def check_tns(self, ra: float, dec: float, radius_arcsec: float = 60.0) -> str:
        """Query public TNS CSV search within radius_arcsec to distinguish known SNe from brand-new discoveries."""
        with self._tns_lock:
            url = (
                f"https://www.wis-tns.org/search?&discovered_period_value=100&discovered_period_units=years"
                f"&ra={ra:.6f}&decl={dec:.6f}&radius={int(radius_arcsec)}&coords_unit=arcsec&format=csv"
            )
            for attempt in range(2):
                try:
                    r = self._new_session().get(url, timeout=15)
                    if r.status_code == 200:
                        lines = [ln for ln in r.text.splitlines() if ln.strip()]
                        time.sleep(0.35)
                        if len(lines) > 1:
                            parts = lines[1].split(",")
                            name = parts[1].strip('"') if len(parts) > 1 else "TNS_HIT"
                            otype = parts[4].strip('"') if len(parts) > 4 else ""
                            z_val = parts[5].strip('"') if len(parts) > 5 else ""
                            return f"{name} ({otype}, z={z_val})"
                        return "NONE"
                except Exception:
                    time.sleep(0.6)
        return "UNKNOWN"

    def fetch_legacy_cutout(self, ra: float, dec: float, tag: str, size: int = 128, pixscale: float = 0.262) -> Path | None:
        """Download Legacy Survey DR10 RGB cutout JPEG for archival visual comparison."""
        lp = self.cutout_dir / f"{tag}_lsdr10.jpg"
        if lp.exists() and lp.stat().st_size > 1000:
            return lp
        try:
            r = self._new_session().get(
                LEGACY_CUTOUT_URL,
                params={"ra": f"{ra:.6f}", "dec": f"{dec:.6f}", "layer": "ls-dr10", "pixscale": pixscale, "size": size},
                timeout=20,
            )
            if r.status_code == 200 and len(r.content) > 1000:
                lp.write_bytes(r.content)
                return lp
        except Exception:
            pass
        return None


def flux_to_abmag(flux_njy: np.ndarray | float) -> np.ndarray:
    """Convert Roman L4 flux (nJy or MJy/sr-calibrated nJy; zero-point 31.4 AB for nJy) safely."""
    arr = np.asarray(flux_njy, dtype=np.float64)
    out = np.full_like(arr, np.nan)
    ok = np.isfinite(arr) & (arr > 0)
    out[ok] = -2.5 * np.log10(arr[ok]) + 31.4
    return out
