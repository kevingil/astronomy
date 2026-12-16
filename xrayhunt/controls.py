"""Deterministic local shifts uniform in area, in arcseconds."""

import numpy as np
from astropy import units as u
from astropy.coordinates import SkyCoord


def shifted(ra, dec, inner, outer, seed, size=128):
    rng = np.random.default_rng(seed)
    radius = np.sqrt(rng.uniform(inner**2, outer**2, size))
    return SkyCoord(ra, dec, unit="deg").directional_offset_by(
        rng.uniform(0, 2 * np.pi, size) * u.rad, radius * u.arcsec
    )


def stellar_comparison(z: float, mass: float, sfr: float, luminosity: float):
    """Compare rest-frame 2–10 keV luminosity with the Lehmer et al. 2016 XRB model."""
    if (
        not np.isfinite([z, mass, sfr, luminosity]).all()
        or z < 0
        or mass <= 0
        or sfr < 0
        or luminosity <= 0
    ):
        raise ValueError(
            "Expected nonnegative redshift and SFR, positive stellar mass and luminosity"
        )
    expected = 10**29.37 * (1 + z) ** 2.03 * mass + 10**39.28 * (1 + z) ** 1.31 * sfr
    return {"expected_erg_s": expected, "observed_over_expected": luminosity / expected}


def hardness(soft: int, hard: int, off_soft: int, off_hard: int, alpha: float):
    """Descriptive only. Do not clip negative net counts into an apparent hard/soft source."""
    if min(soft, hard, off_soft, off_hard) < 0 or not 0 < alpha < np.inf:
        raise ValueError("Expected nonnegative counts and positive finite area ratio")
    s = soft - alpha * off_soft
    h = hard - alpha * off_hard
    return {"net_soft": s, "net_hard": h, "hardness": (h - s) / (h + s) if min(h, s) > 0 else None}
