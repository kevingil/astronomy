"""Fit image brightness with explicit seeing. All fits use only the first two nights."""

from mass import *
from field import x, y, r, sideA, along, across
from scipy.optimize import least_squares
from scipy.ndimage import gaussian_filter

d = np.load(str(scratch) + "/j41line.npz")
F = d["F"]
U = d["U"]
S = d["S"]
ps = d["ps"]
sigma = np.array([np.sqrt(np.mean(g**2)) / 2.35482 / 0.2 for g in [ps[:2], ps[2:]]])
mask = r < 7.7
fieldmask = (r < 7.7) & (x < 6.5) & (x > -3.5) & (y > -4.8) & (y < 6.8)


# Coordinate basis used by lens and comparison fits.
def ellipse(q, u, v):
    h, a, b, l, j, c = q
    e = (u - a) / l
    return h * np.exp(-0.5 * (e * e + ((v - b) / j - c * e) ** 2))


def make(q, u, v):
    return sum(ellipse(block, u, v) for block in q.reshape(-1, 6))


def surfaces(model):
    name = model["name"]
    if name in ["single", "pair", "clumpy", "disk2"]:
        return x, y
    return ray(model["mass"], x, y)


def fit(name):
    n = {"single": 1, "pair": 2, "clumpy": 4, "disk2": 3}.get(name, 2)
    fitted = name in ["extended", "weakmass", "strongmass", "tied"]
    lens = name not in ["single", "pair", "clumpy", "disk2"]
    mode = {"extended": "joint", "weakmass": "light", "strongmass": "heavy"}.get(
        name, name
    )
    p0 = initial(mode) if lens else np.zeros(11)
    if lens:
        a, b = coords(p0, np.array([A, B])).mean(0)
        q = [360, a, b, 0.15, 0.17, 0.05, 70, a - 0.13, b - 0.20, 0.34, 0.21, -0.25]
    else:
        q = [
            230,
            *A,
            0.5,
            0.85,
            -0.2,
            175,
            *B,
            0.71,
            1.01,
            0.7,
            110,
            0.1,
            -2.02,
            1.21,
            0.53,
            0.25,
            48,
            2.9,
            1.3,
            0.4,
            1.2,
            0.65,
        ][: 6 * n]
        if n == 1:
            q = [120, 0.6, 0.5, 2.1, 1.6, 1.0]
    low = [0, -7, -7, 0.045 if lens else 0.13, 0.045 if lens else 0.13, -3.0] * n
    high = [900, 7, 7, 4, 4, 3.0] * n
    # Twofold spatial subsampling for the fit. Full sampling for final predictions.
    stride = 2
    sx, sy = x[::2, ::2], y[::2, ::2]
    basis0 = basis(sx, sy)
    m = mask[::2, ::2]

    def residual(z):
        p = z[-11:] if fitted else p0
        u, v = ray(p, sx, sy, fixed=basis0) if lens else (sx, sy)
        m0 = gaussian_filter(make(z[: 6 * n], u, v), sigma[0] / stride)
        a = (m0 - F[0, ::stride, ::stride])[m] / (32.0 / stride)
        if fitted:
            a = np.r_[a, constraint(p, mode) * 2]
        if name == "tied":
            a = np.r_[
                a,
                (coords(p, np.array([A, B]))[0] - coords(p, np.array([A, B]))[1])
                / 0.003,
            ]
        return a

    z0 = np.r_[q, p0] if fitted else q
    bounds = (np.r_[low, lo], np.r_[high, hi]) if fitted else (low, high)
    res = least_squares(
        residual, z0, bounds=bounds, max_nfev=120, x_scale="jac", ftol=2e-6
    )
    # Refine using the native 0.2 arcsec samples.
    stride = 1
    sx, sy = x, y
    m = mask
    basis0 = basis(sx, sy)
    res = least_squares(
        residual, res.x, bounds=bounds, max_nfev=65, x_scale="jac", ftol=2e-6
    )
    p = res.x[-11:] if fitted else p0
    pars = res.x[: 6 * n]
    return dict(name=name, mass=p, light=pars)


def metrics(m):
    p = m["mass"]
    q = m["light"]
    src = make(q, *surfaces(m))
    out = dict(model=m["name"])
    for i, tag in enumerate(["train", "test"]):
        a = gaussian_filter(src, sigma[i]) - F[i]
        for area, key in [
            (mask, "all"),
            (fieldmask, "central"),
            (fieldmask & sideA, "A"),
            (fieldmask & ~sideA, "B"),
        ]:
            out[tag + "_" + key] = round(np.sqrt(np.mean(a[area] ** 2)), 3)
    if np.any(p):
        out["ab"] = round(
            np.linalg.norm(np.diff(coords(p, np.array([A, B])), axis=0)), 4
        )
        out["outer"] = round(np.linalg.norm(np.diff(coords(p, outer, 1.0), axis=0)), 4)
        out["parity"] = " ".join(
            "%.3f" % j for j in np.linalg.det(jac(p, np.array([A, B])))
        )
    else:
        out.update(ab="", outer="", parity="")
    return out


cases = [
    "outer",
    "joint",
    "light",
    "heavy",
    "extended",
    "weakmass",
    "strongmass",
    "tied",
    "single",
    "pair",
    "disk2",
    "clumpy",
]


def load_models():
    return [
        dict(
            name=m["model"],
            mass=np.array([float(m[k]) for k in names]),
            light=np.fromstring(m["light"], sep=" "),
        )
        for m in read("models.csv")
    ]


if __name__ == "__main__":
    from concurrent.futures import ProcessPoolExecutor

    rows = []
    checks = []
    with ProcessPoolExecutor(3) as pool:
        for m in pool.map(fit, cases):
            info = metrics(m)
            print(info, flush=True)
            checks.append(info)
            rows.append(
                dict(
                    model=m["name"],
                    **dict(zip(names, m["mass"])),
                    light=" ".join(map(str, m["light"])),
                )
            )
    save("models.csv", rows)
    save("brightness.csv", checks)
