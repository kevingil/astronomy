"""Empirical point-source photometry on one locally uniform, well-sampled image.

Pixel coordinates are zero-based (x,y). Input calibrator fluxes set output units.
The caller must apply quality masks and select isolated, unsaturated stars.
"""

import numpy as np
from scipy.ndimage import map_coordinates
from scipy.optimize import curve_fit
from scipy.stats import median_abs_deviation as mad


def stamps(image, xy, radius):
    xy = np.asarray(xy, float)
    if xy.ndim != 2 or xy.shape[1] != 2 or not np.all(np.isfinite(xy)):
        raise ValueError("Expected finite (x,y) positions")
    j, i = np.mgrid[-radius : radius + 1, -radius : radius + 1]
    x = xy[:, 0, None, None] + i
    y = xy[:, 1, None, None] + j
    return map_coordinates(
        image, [y, x], order=1, mode="constant", cval=np.nan, output=float
    )


def template(image, xy, flux, radius=6):
    """Align stars by their catalog positions, subtract local sky, scale by reference flux."""
    flux = np.asarray(flux, float)
    if flux.shape != (len(xy),) or (flux <= 0).any() or not np.isfinite(flux).all():
        raise ValueError("Require one positive flux per star")
    s = stamps(image, xy, radius)
    if len(s) < 5 or not np.isfinite(s).all():
        raise ValueError("Need at least five complete, unmasked star stamps")
    j, i = np.mgrid[-radius : radius + 1, -radius : radius + 1]
    sky = np.median(s[:, np.hypot(i, j) >= radius - 1], axis=1)
    stars = (s - sky[:, None, None]) / flux[:, None, None]
    psf = np.median(stars, axis=0)

    def gaussian(pos, amp, dx, dy, width, bg):
        u, v = pos
        return amp * np.exp(-((u - dx) ** 2 + (v - dy) ** 2) / (2 * width**2)) + bg

    params, _ = curve_fit(
        gaussian, (i.ravel(), j.ravel()), psf.ravel(), p0=[psf.max(), 0, 0, 1.3, 0]
    )
    _, dx, dy, width, _ = params
    if width <= 0 or width * 2.355 >= radius or np.hypot(dx, dy) > 1:
        raise ValueError(
            "Check registration and stamp size before interpreting the fit"
        )
    return psf, stars, np.array([dx, dy, width * 2.355])


def amplitudes(stamps, psf):
    """Least-squares amplitudes with one free constant background per stamp."""
    w = psf - np.mean(psf)
    if not np.isfinite(w).all() or np.sum(w * w) == 0:
        raise ValueError("Invalid PSF")
    return np.sum(stamps * w, axis=(-2, -1)) / np.sum(w * w)


def measure(image, xy, controls, psf, stars):
    """Return background-centered fluxes, local scatter, empirical ranks and injection checks."""
    r = psf.shape[0] // 2
    target = stamps(image, xy, r)
    cmp = stamps(image, controls, r)
    if not np.isfinite(target).all():
        raise ValueError("Masked target or image edge")
    good = np.isfinite(cmp).all(axis=(1, 2))
    cmp = cmp[good]
    if len(cmp) < 50:
        raise ValueError("Insufficient controls")
    c = amplitudes(cmp, psf)
    med = np.median(c)
    c -= med
    sig = mad(c, scale="normal")
    if sig <= 0:
        raise ValueError("No measurable local scatter")
    flux = amplitudes(target, psf) - med
    # Each injected stellar profile is left out of its own recovery template.
    injected = 5 * sig
    ratios = []
    recovered = []
    for k, star in enumerate(stars):
        other = np.median(np.delete(stars, k, axis=0), axis=0)
        ratios.append(amplitudes(star, other))
        baseline = amplitudes(cmp, other)
        new = amplitudes(cmp + injected * star, other)
        recovered.append((new - np.median(baseline)) / mad(baseline, scale="normal"))
    return dict(
        flux=flux,
        scatter=sig,
        comparison=c,
        valid=good,
        n_ge=(c[:, None] >= flux).sum(axis=0),
        ratios=np.asarray(ratios),
        recovery=np.mean(np.asarray(recovered) >= 3),
    )
