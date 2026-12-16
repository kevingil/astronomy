"""Estimate a stellar line-of-sight width. This is not a dynamical mass measurement."""

from acquire import *
from scipy.optimize import nnls, minimize
from scipy.ndimage import gaussian_filter1d
from scipy.stats import median_abs_deviation as mad
from astropy.constants import c
from astropy import units as u
from astropy.wcs import FITSFixedWarning
import warnings

warnings.filterwarnings("ignore", category=FITSFixedWarning)


def product(j, b):
    if b in ["C", "Ca"]:
        with fits.open(out / f"{j}-{b}.fits") as hd:
            a = hd["DATA"].data
            assert hashlib.sha256(a.tobytes()).hexdigest() == next(
                t["sha"] for t in read("spectra.csv") if t["key"] == f"{j}-{b}"
            )
            w = WCS(hd["DATA"].header)
            lam = w.spectral.pixel_to_world_values(np.arange(len(a))) * 1e10
            pos = np.array(w.celestial.world_to_pixel_values(*bcg)) - [
                float(align[j][k]) for k in ("dx", "dy")
            ]
    else:
        h = np.load(out.parent / "muse" / f"core-{j}-{b}.npz")
        a = h["flux"]
        lam = h["wave"]
        assert hashlib.sha256(a.tobytes()).hexdigest() == next(
            t["science_sha"]
            for t in read("../muse/core-inputs.csv")
            if t["j"] == str(j) and t["start"] == str(b)
        )
        pos = cen + [float(align[j][k]) for k in ("x", "y")]
    y, x = np.indices(a.shape[1:])
    return lam, a, (x - pos[0]) * 0.2, (y - pos[1]) * 0.2


def aperture(b, rad):
    spec = []
    for j in range(4):
        w, a, x, y = product(j, b)
        r = np.hypot(x, y)
        spec.append([np.mean(a[:, r < q], axis=1) for q in rad])
    return w, np.array(spec)


def fit(w, s, band, exclude=False):
    z0 = 0.419479
    data = np.load(out / "emiles.npz")
    valid = (data["lam"] > w.min() / 1.42 - 100) & (data["lam"] < w.max() / 1.42 + 100)
    lam = data["lam"][valid]
    T = data["templates"][valid, 12:22:3, 2:].reshape(len(lam), -1)
    T = T / T.mean(0)
    obs = s / np.median(s)
    # Low-order additive continuum removed consistently from data and template columns.
    use = (w > 5460) & (w < 6370) if band == "Ca" else (w > 7180) & (w < 7640)
    for line in [5577, 5890, 5896, 6300, 6364, 7341, 7402, 7447, 7524, 7570]:
        use &= abs(w - line) > 5
    if exclude:
        use &= (w > 5700) if band == "Ca" else (abs(w - 7347) > 38)
    use &= np.isfinite(obs)
    fwhm = np.median(data["fwhm"][valid])
    vstep = 299792.458 * np.median(np.diff(lam)) / np.mean(lam)

    def template(p):
        vel, sig = p
        wid = np.sqrt(
            sig**2
            + ((2.6 / (1 + z0)) ** 2 - fwhm**2)
            * (299792.458 / np.mean(lam) / 2.355) ** 2
        )
        mat = gaussian_filter1d(T, wid / vstep, axis=0)
        return np.array(
            [np.interp(w / ((1 + z0) * (1 + vel / 299792.458)), lam, t) for t in mat.T]
        ).T

    poly = np.polynomial.legendre.legvander((w - w[use].mean()) / np.ptp(w[use]) * 2, 5)

    def resid(p):
        M = np.column_stack([obs, template(p)])[use]
        B = poly[use]
        M -= B @ np.linalg.lstsq(B, M, rcond=None)[0]
        coefs = nnls(M[:, 1:], M[:, 0])[0]
        return M[:, 0] - M[:, 1:] @ coefs

    p = [0, 280]
    for it in range(3):
        res = minimize(
            lambda z: np.sum(resid(z) ** 2),
            p,
            bounds=[(-500, 500), (110, 620)],
            method="Powell",
            tol=0.0002,
        )
        p = res.x
        rr = resid(p)
        if it < 2:
            use[use] = abs(rr) < 4 * mad(rr, scale="normal")
    # Isothermal equivalence as a rough scale only.
    efficiency = (
        Planck18.angular_diameter_distance(0.424, 1.771)
        / Planck18.angular_diameter_distance(1.771)
    ).value
    theta = 4 * np.pi * (p[1] / 299792.458) ** 2 * efficiency * 206264.806
    return dict(
        offset_kms=round(p[0], 1),
        width_kms=round(p[1], 1),
        rms=round(np.std(rr), 4),
        pixels=use.sum(),
        sis_arcsec=round(theta, 3),
    )


if __name__ == "__main__":
    rows = []
    for b in ["Ca", 7050]:
        rad = [0.65, 1.0, 1.5, 2.0]
        w, s = aperture(b, rad)
        print(b, w[[0, -1]], s.shape)
        for i, r in enumerate(rad):
            for key, k in [
                ("all", slice(None)),
                ("early", slice(0, 2)),
                ("late", slice(2, 4)),
            ]:
                for exc in [False, True] if key == "all" else [False]:
                    row = dict(
                        band=b,
                        radius=r,
                        sample=key,
                        exclude=int(exc),
                        **fit(w, s[k, i].mean(0), b, exc),
                    )
                    rows.append(row)
                    if key == "all":
                        print(row, flush=True)
    save("stellar.csv", rows)
