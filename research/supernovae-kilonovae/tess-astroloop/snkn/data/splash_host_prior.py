"""Villar SPLASH-Inspired Local Host-Galaxy Context & Extragalactic Physical Prior (arXiv:2506.00121).

Uses our local 18,708-galaxy GLADE+ catalog inside runs/discovery_hub.db (cKDTree lookup in <0.05ms,
zero network latency!) to associate any candidate transient with nearby galaxies within <= 120 arcsec:
  - Projected physical offset (kpc): AT2017gfo KNe sit at 1-30 kpc; SNe at 0-25 kpc; off-nuc TDEs 1-15 kpc
  - Implied peak absolute magnitude M_T = T_peak - 5*log10(dL/Mpc) - 25:
      * Kilonova physical window: M_T in [-17.2, -13.8]
      * Supernova / LFBOT / TDE window: M_T in [-21.5, -16.2]
  - Additive splash_bonus in [0.0, +0.60]: boosts genuine extragalactic candidates without EVER
    penalizing hostless / faint-uncataloged-host transients!
"""

from __future__ import annotations

import math
import sqlite3
from pathlib import Path
from typing import Any

import numpy as np
from scipy.spatial import cKDTree

ROOT = Path(__file__).resolve().parents[2]


def _radec_to_xyz(ra_deg: np.ndarray, dec_deg: np.ndarray) -> np.ndarray:
    ra = np.deg2rad(ra_deg)
    dec = np.deg2rad(dec_deg)
    cd = np.cos(dec)
    return np.column_stack([cd * np.cos(ra), cd * np.sin(ra), np.sin(dec)]).astype(np.float64)


class SplashHostPrior:
    """Fast local GLADE+ cKDTree host-galaxy associator & physical absolute-magnitude prior."""

    def __init__(self, db_path: Path | None = None):
        self.db_path = db_path or (ROOT / "runs" / "discovery_hub.db")
        self.tree: cKDTree | None = None
        self.ra = np.empty(0, dtype=np.float64)
        self.dec = np.empty(0, dtype=np.float64)
        self.dl_mpc = np.empty(0, dtype=np.float32)
        self.kmag = np.empty(0, dtype=np.float32)
        self.glade_ids: list[str] = []
        self._load()

    def _load(self) -> None:
        if not self.db_path.exists():
            return
        try:
            con = sqlite3.connect(str(self.db_path), timeout=5.0)
            rows = con.execute(
                "SELECT DISTINCT glade_id, ra, dec, dL_mpc, kmag FROM targets "
                "WHERE dL_mpc > 0.5 AND dL_mpc < 400.0 AND ra IS NOT NULL AND dec IS NOT NULL"
            ).fetchall()
            con.close()
            if not rows:
                return
            self.glade_ids = [str(r[0] or "") for r in rows]
            self.ra = np.array([float(r[1]) for r in rows], dtype=np.float64)
            self.dec = np.array([float(r[2]) for r in rows], dtype=np.float64)
            self.dl_mpc = np.array([float(r[3]) for r in rows], dtype=np.float32)
            self.kmag = np.array([float(r[4]) if r[4] is not None else 13.5 for r in rows], dtype=np.float32)
            self.tree = cKDTree(_radec_to_xyz(self.ra, self.dec))
        except Exception:
            self.tree = None

    def query(
        self,
        ra_deg: float,
        dec_deg: float,
        peak_mag: float | None = None,
        max_arcsec: float = 120.0,
    ) -> dict[str, Any]:
        """Return nearest nearby galaxy match, physical offset (kpc), implied M_T, and SPLASH prior bonus."""
        if self.tree is None or not (np.isfinite(ra_deg) and np.isfinite(dec_deg)):
            return {
                "has_host": False,
                "splash_bonus": 0.0,
                "splash_class_hint": "field_or_faint_host",
                "host_arcsec": 999.0,
                "dL_mpc": 0.0,
                "proj_kpc": 999.0,
                "implied_M_T": 0.0,
            }
        xyz = _radec_to_xyz(np.array([ra_deg]), np.array([dec_deg]))[0]
        # Chord distance for max_arcsec on unit sphere
        max_chord = 2.0 * math.sin(math.radians(max_arcsec / 3600.0) * 0.5)
        dist_ch, idx = self.tree.query(xyz, k=1, distance_upper_bound=max_chord)
        if not np.isfinite(dist_ch) or idx >= len(self.ra):
            return {
                "has_host": False,
                "splash_bonus": 0.0,
                "splash_class_hint": "field_or_faint_host",
                "host_arcsec": 999.0,
                "dL_mpc": 0.0,
                "proj_kpc": 999.0,
                "implied_M_T": 0.0,
            }

        sep_rad = 2.0 * math.asin(min(1.0, float(dist_ch) * 0.5))
        sep_as = math.degrees(sep_rad) * 3600.0
        dl = float(self.dl_mpc[idx])
        km = float(self.kmag[idx])
        # Projected physical offset in kpc: dL(Mpc) * 1000 * sep_rad
        proj_kpc = dl * 1000.0 * sep_rad
        dm = 5.0 * math.log10(max(dl, 0.5)) + 25.0
        abs_m = (float(peak_mag) - dm) if (peak_mag is not None and np.isfinite(peak_mag) and peak_mag < 30.0) else -17.5
        host_mk = km - dm  # massive galaxy: M_K < -23

        bonus = 0.0
        hint = "extragalactic_host"
        if proj_kpc <= 40.0:
            # Proximity weight (peaks inside 25 kpc)
            w_prox = math.exp(-0.5 * (proj_kpc / 18.0) ** 2)
            # Massive stellar-mass boost (KNe & SNe Ia trace K-band stellar mass!)
            w_mass = 1.0 if host_mk <= -22.5 else 0.7
            if -17.2 <= abs_m <= -13.8 and dl <= 120.0:
                bonus = 0.60 * w_prox * w_mass
                hint = "kn_physical_window"
            elif -21.5 <= abs_m <= -16.0:
                bonus = 0.45 * w_prox * w_mass
                hint = "sn_lfbot_physical_window"
            else:
                bonus = 0.15 * w_prox

        return {
            "has_host": True,
            "glade_id": self.glade_ids[idx],
            "host_arcsec": round(sep_as, 2),
            "dL_mpc": round(dl, 2),
            "host_kmag": round(km, 2),
            "proj_kpc": round(proj_kpc, 2),
            "implied_M_T": round(abs_m, 2),
            "splash_bonus": round(float(bonus), 3),
            "splash_class_hint": hint,
        }


_GLOBAL_SPLASH: SplashHostPrior | None = None


def get_splash_host_prior() -> SplashHostPrior:
    global _GLOBAL_SPLASH
    if _GLOBAL_SPLASH is None:
        _GLOBAL_SPLASH = SplashHostPrior()
    return _GLOBAL_SPLASH
