import numpy as np


def sep_deg(ra1, dec1, ra2, dec2):
    r1, d1, r2, d2 = map(np.radians, (ra1, dec1, ra2, dec2))
    s = np.sin((d2 - d1) / 2) ** 2 + np.cos(d1) * np.cos(d2) * np.sin((r2 - r1) / 2) ** 2
    return np.degrees(2 * np.arcsin(np.sqrt(np.clip(s, 0, 1))))


def in_ellipse(ra0, dec0, a_deg, b_deg, pa_deg, ra, dec, scale=1.0):
    """Fermi 95% ellipse test. PA measured east of north. Returns (inside, r_norm)."""
    if not (
        0 < b_deg <= a_deg
        and scale > 0
        and np.isfinite([pa_deg, a_deg, scale]).all()
        and np.isfinite(ra0).all()
        and np.isfinite(dec0).all()
    ):
        raise ValueError("Invalid ellipse")
    dra = np.radians(np.asarray(ra) - ra0)
    d, d0 = np.radians(dec), np.radians(dec0)
    east = np.cos(d) * np.sin(dra)
    north = np.sin(d) * np.cos(d0) - np.cos(d) * np.sin(d0) * np.cos(dra)
    forward = np.sin(d) * np.sin(d0) + np.cos(d) * np.cos(d0) * np.cos(dra)
    dx = np.degrees(np.arctan2(east, forward))
    dy = np.degrees(np.arcsin(np.clip(north, -1, 1)))
    pa = np.radians(pa_deg)
    u = dx * np.sin(pa) + dy * np.cos(pa)  # along major axis
    v = dx * np.cos(pa) - dy * np.sin(pa)  # along minor axis
    r = np.sqrt((u / (a_deg * scale)) ** 2 + (v / (b_deg * scale)) ** 2)
    return r <= 1.0, r
