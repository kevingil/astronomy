"""Conditional projected mass model. Coordinates and deflections in arcsec."""

from data import *

# Approximate Euclid VIS knots close to the two z=1.771 extraction locations.
outer = np.array([[7.60, 2.48], [4.08, -5.84]])
# Softened galaxy deflections. Positions from Euclid MER. Amplitudes relative to the southern member.
members = [
    (-3.17, -3.96, 1.0),
    (-0.60, 7.17, 1.0),
    (-7.03, 2.36, 0.7),
    (5.19, 7.23, 0.65),
]
names = "b t core e1 e2 dx dy g1 g2 bcg sat".split()
central = np.array([5.8, 0.57, 1.65, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.86, 0.32])
spread = np.array([1.35, 0.22, 1.5, 0.12, 0.12, 0.75, 0.75, 0.07, 0.07, 0.35, 0.18])
lo = np.array([2.5, 0.18, 0.1, -0.22, -0.22, -1.8, -1.8, -0.17, -0.17, 0.15, 0.0])
hi = np.array([9.0, 0.98, 5, 0.22, 0.22, 1.8, 1.8, 0.17, 0.17, 1.65, 0.8])


def basis(x, y):
    r = np.sqrt(x * x + y * y + 0.09**2)
    sx, sy = 0.0, 0.0
    for a, b, w in members:
        h = w / np.sqrt((x - a) ** 2 + (y - b) ** 2 + 0.15**2)
        sx = sx + h * (x - a)
        sy = sy + h * (y - b)
    return x / r, y / r, sx, sy


def ray(p, x, y, f=ratio, fixed=None):
    b, t, c, a, h, dx, dy, g, k, l, s = p
    u, v = x - dx, y - dy
    m, n = (1 - a) * u - h * v, (1 + a) * v - h * u
    amp = b / 7.5 * ((7.5**2 + c * c) / (c * c + u * m + v * n)) ** (0.5 * t)
    i, j, r, w = basis(x, y) if fixed is None else fixed
    return x - f * (amp * m + g * x + k * y + l * i + s * r), y - f * (
        amp * n + k * x - g * y + l * j + s * w
    )


def coords(p, pts, f=ratio):
    return np.stack(ray(p, *pts.T, f), axis=-1)


def jac(p, pts, f=ratio):
    return np.stack(
        [
            (coords(p, pts + q, f) - coords(p, pts - q, f)) / 0.002
            for q in np.eye(2) * 0.001
        ],
        -1,
    )


def constraint(p, mode):
    # Priors are regularizers, not measured uncertainties.
    d = coords(p, outer, 1.0)
    J = jac(p, outer, 1.0)
    tangent = np.array([[0, 1], [0.72, 0.694]])
    tang = (J @ tangent[..., None])[..., 0]
    u = coords(p, np.array([A, B]))
    out = [(p - central) / spread, (d[0] - d[1]) / 0.25, tang.ravel() / 0.145]
    if mode != "outer":
        out.append((u[0] - u[1]) / 0.11)
    if mode == "heavy":
        out.extend([np.array([(p[9] - 1.25) / 0.10, (p[10] - 0.50) / 0.09])])
    if mode == "light":
        out.extend([np.array([(p[9] - 0.45) / 0.10, (p[10] - 0.12) / 0.08])])
    return np.concatenate(out)


def initial(mode):
    from scipy.optimize import least_squares

    return least_squares(lambda a: constraint(a, mode), central, bounds=(lo, hi)).x


if __name__ == "__main__":
    for name in ["outer", "joint", "light", "heavy"]:
        p = initial(name)
        pts = np.array([A, B])
        print(
            name,
            p.round(3),
            coords(p, pts).round(3),
            np.linalg.det(jac(p, pts)).round(3),
        )
