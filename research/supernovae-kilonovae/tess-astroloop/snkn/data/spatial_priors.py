"""AstroLoop v0.7.0: 2D Spatial Gaia DR3 Foreground-Star & Variable-Star Prior Maps.

Projects cataloged Galactic foreground stars (parallax / proper motion) and Gaia DR3 VARIABLE
stars directly onto the exact 9x9 TESS core pixel grid via the cutout's FITS WCS so AstroLoopCube
v0.7.0 knows spatially which pixels contain foreground stars vs extragalactic host light!
"""

from __future__ import annotations

from typing import Any

import numpy as np
from astropy.coordinates import SkyCoord
from astropy.io import fits
from astropy.wcs import WCS

from ..physics import make_tess_epsf


def rasterize_gaia_spatial_priors(
    wcs_hdr: str | None,
    gaia_rows: list[dict[str, Any]],
    core_origin_xy: tuple[int, int] = (4, 4),
    core_size: int = 9,
    psf_sigma: float = 0.85,
) -> np.ndarray:
    """Rasterize Gaia DR3 sources onto a (core_size, core_size, 2) spatial prior map.

    Channels:
      - ch 0: Foreground Galactic star PSF density (log1p flux proxy for Plx >= 0.25 mas or PM >= 3 mas/yr)
      - ch 1: Known Gaia DR3 VARIABLE star PSF mask (0..1)
    Strictly sign-invariant (unsigned static spatial context) -> preserves exact sign = +-1 equivariance!
    """
    out = np.zeros((core_size, core_size, 2), dtype=np.float32)
    if not wcs_hdr or not gaia_rows:
        return out
    try:
        wcs = WCS(fits.Header.fromstring(wcs_hdr, sep="\n"))
    except Exception:
        return out

    x0, y0 = float(core_origin_xy[0]), float(core_origin_xy[1])
    for g in gaia_rows:
        if "_error" in g:
            continue
        try:
            ra = float(g.get("RA_ICRS") if g.get("RA_ICRS") is not None else g.get("ra"))
            dec = float(g.get("DE_ICRS") if g.get("DE_ICRS") is not None else g.get("dec"))
            gmag = float(g.get("Gmag") if g.get("Gmag") is not None else 21.0)
            plx = float(g.get("Plx") or 0.0)
            pm = float(g.get("PM") or 0.0)
            is_var = str(g.get("VarFlag", "")).upper() == "VARIABLE"
        except Exception:
            continue
        if not (np.isfinite(ra) and np.isfinite(dec) and np.isfinite(gmag)):
            continue
        try:
            px, py = wcs.world_to_pixel(SkyCoord(ra, dec, unit="deg"))
            lx, ly = float(px) - x0, float(py) - y0
        except Exception:
            continue
        if not (-2.0 <= lx <= core_size + 1.0 and -2.0 <= ly <= core_size + 1.0):
            continue

        psf = make_tess_epsf((core_size, core_size), lx, ly, sigma=psf_sigma, oversample=2).astype(np.float32)
        psf_norm = psf / max(float(psf.max()), 1e-6)
        is_fg = (abs(plx) >= 0.25) or (pm >= 3.0) or (gmag <= 15.0)
        if is_fg and gmag <= 19.5:
            # Flux proxy scaled cleanly into ~[0, 1.5]
            flux_proxy = float(10.0 ** (-0.4 * (gmag - 18.0)))
            out[:, :, 0] += np.log1p(flux_proxy) * psf_norm / 6.0
        if is_var:
            out[:, :, 1] = np.maximum(out[:, :, 1], psf_norm)

    out[:, :, 0] = np.clip(out[:, :, 0], 0.0, 2.0)
    out[:, :, 1] = np.clip(out[:, :, 1], 0.0, 1.0)
    return out
