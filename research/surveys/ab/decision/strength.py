"""Foreground normalization grid. Never constrain the positions of A and B to match."""

from acquire import *
from kinematics import *
from overlap import count
from concurrent.futures import ProcessPoolExecutor
import os


def evaluate(job):
    strength, use_light = job
    fixed = np.arange(11) != 9

    def unpack(t):
        return np.insert(t, 9, strength)

    def prior(t):
        return constraint(unpack(t), "outer")

    start = least_squares(prior, central[fixed], bounds=(lo[fixed], hi[fixed])).x
    lower = np.array([0, -7, -7, 0.045, 0.045, -3] * 2)
    upper = np.array([900, 7, 7, 4, 4, 3] * 2)
    base0 = basis(x, y)

    def fun(z):
        t = z[12:] if use_light else start
        u, v = ray(unpack(t), x, y, fixed=base0)
        pred = gaussian_filter(make(z[:12], u, v), sigma[0])
        return np.r_[((pred - F[0]) / 32.0)[mask], prior(t) * 2]

    starts = []
    for model in load_models():
        if model["name"] not in ("strongmass", "extended"):
            continue
        q = model["light"].copy()
        t = model["mass"][fixed] if use_light else start
        q.reshape(2, 6)[:, 1:3] += np.mean(
            coords(unpack(t), np.array([A, B]))
            - coords(model["mass"], np.array([A, B])),
            axis=0,
        )
        z = np.r_[q, t] if use_light else q
        bounds = (
            (np.r_[lower, lo[fixed]], np.r_[upper, hi[fixed]])
            if use_light
            else (lower, upper)
        )
        starts.append(
            least_squares(
                fun, z, bounds=bounds, max_nfev=100, x_scale="jac", ftol=2.0e-6
            )
        )
    sol = min(starts, key=lambda it: it.cost)
    p = unpack(sol.x[12:] if use_light else start)
    label = f"grid{strength}-{use_light}"
    m = dict(name=label, light=sol.x[:12], mass=p)
    scores = run((m, False))
    shape = metrics(m)
    pt = coords(p, B[None, :])
    has = count(p, pt, "A")[0]
    return dict(
        bcg=strength,
        fit_inner=int(use_light),
        B_in_A=int(has),
        separation=shape["ab"],
        outer=shape["outer"],
        parity=shape["parity"],
        rms=shape["test_all"],
        spec=scores["test_spec_rms"],
        bright=scores["test_spec_bright"],
        converged=int(sol.success),
        params=" ".join(map(str, np.r_[p, m["light"]])),
    )


if __name__ == "__main__":
    os.chdir(Path(__file__).resolve().parents[1] / "inversion")
    with ProcessPoolExecutor(3) as pool:
        save(
            "../decision/grid.csv",
            list(
                pool.map(
                    evaluate,
                    [
                        (q, b)
                        for q in [1.0, 1.25, 1.55, 1.75, 2.05, 2.35]
                        for b in (False, True)
                    ],
                )
            ),
        )
