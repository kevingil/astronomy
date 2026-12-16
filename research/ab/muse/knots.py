"""Assess NE velocity offsets across the same four blocks, controlling aperture placement."""

from vet import *
from scipy.optimize import least_squares
from astropy.cosmology import Planck18


def linefit(u, s, restwave):
    c = air(restwave * 1.40935)
    q = np.abs(u - c) < 14
    v = u[q]
    a = s[q]

    def err(p):
        peak, center, w, b, m = p
        return peak * np.exp(-0.5 * ((v - center) / w) ** 2) + b + m * (v - c) - a

    fit = least_squares(
        err,
        [
            np.max(a) - np.median(a),
            v[np.argmax(np.where(abs(v - c) < 6, a, -np.inf))],
            1.4,
            np.median(a),
            0,
        ],
        bounds=([0, c - 9, 0.65, -np.inf, -np.inf], [np.inf, c + 9, 5, np.inf, np.inf]),
    )
    p = fit.x
    return vac(p[1]) / restwave - 1, p[0] * p[2], p[2], mad(fit.fun)


def run():
    d = np.load("ne-spectra.npz")
    out = []
    for j in range(4):
        for k in ["O3", "weak", "Ha", "Hb"]:
            for i in (224, 223, 226):
                z, h, s, n = linefit(d["wave"][j], d["spec"][j, i], rest[k])
                if i == 224:
                    z0 = z
                out.append(
                    dict(
                        block=j,
                        line=k,
                        trial=i,
                        z=round(z, 7),
                        delta_kms=round(299792.458 * (z - z0) / (1 + z0), 1),
                        amp_sigma=round(h, 3),
                        width=round(s, 3),
                        residual=round(n, 3),
                    )
                )
    save("ne-knots.csv", out)
    print("scale", Planck18.kpc_proper_per_arcmin(0.4091).to("kpc/arcsec"))


if __name__ == "__main__":
    run()
