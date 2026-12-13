import numpy as np


def sep_deg(ra1, dec1, ra2, dec2):
    r1, d1, r2, d2 = map(np.radians, (ra1, dec1, ra2, dec2))
    s = np.sin((d2 - d1) / 2) ** 2 + np.cos(d1) * np.cos(d2) * np.sin((r2 - r1) / 2) ** 2
    return np.degrees(2 * np.arcsin(np.sqrt(s)))


def in_ellipse(ra0, dec0, a_deg, b_deg, pa_deg, ra, dec, scale=1.0):
    """Fermi 95% ellipse test. PA measured east of north. Returns (inside, r_norm)."""
    dx = (np.asarray(ra) - ra0) * np.cos(np.radians(dec0))   # east
    dx = (dx + 180) % 360 - 180
    dy = np.asarray(dec) - dec0                               # north
    pa = np.radians(pa_deg)
    u = dx * np.sin(pa) + dy * np.cos(pa)    # along major axis
    v = dx * np.cos(pa) - dy * np.sin(pa)    # along minor axis
    r = np.sqrt((u / (a_deg * scale)) ** 2 + (v / (b_deg * scale)) ** 2)
    return r <= 1.0, r
