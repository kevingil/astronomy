"""Fit the outer absorption arc, then test the inner [O II] pair with and without mass adjustment."""

from strength import *
from scipy.ndimage import map_coordinates

maps = np.load(out / "map.npz")
W, N = maps["x"][::2, ::2], maps["y"][::2, ::2]
stack = maps["d"][:, 1:, ::2, ::2]
# A broad union mask avoids [O II] emission in the Fe II band. Mg II is separately usable there.
area = (np.hypot(W, N) < 9.5) & (np.hypot(W, N) > 3.0)
clean = (np.hypot(W - 3.3, N - 3.6) > 2.7) & (np.hypot(W + 1, N + 1.3) > 2.7)


def calc(band):
    fe, mg = stack[band].mean(0)
    return np.where(clean, (fe + mg) / 2, mg)


images = [calc(slice(0, 2)), calc(slice(2, 4))]
fixed = np.arange(11) != 9
lsrc = np.array([0, -7, -7, 0.045, 0.045, -3.0])
usrc = np.array([900, 7, 7, 4, 4, 3.0])
bb = basis(W, N)
ib = basis(x, y)


def task(job):
    scale, mode = job

    def full(q):
        return np.insert(q, 9, scale)

    def arc(p, l, j):
        a, b = ray(p, W, N, 1.0, fixed=bb)
        return (gaussian_filter(make(l, a, b), sigma[j]) - images[j])[area]

    def gas(p, l, j):
        a, b = ray(p, x, y, fixed=ib)
        return (gaussian_filter(make(l, a, b), sigma[j]) - F[j])[mask]

    def joint(z, weight):
        p = full(z[:10])
        res = np.r_[(p - central) / spread, arc(p, z[10:16], 0) / 0.47]
        if weight:
            res = np.r_[res, weight * gas(p, z[16:], 0) / 11.0]
        return res

    sols = []
    for m in read("grid.csv"):
        if float(m["bcg"]) != scale:
            continue
        z = np.fromstring(m["params"], sep=" ")
        p = z[:11]
        a, b = coords(p, outer, 1.0).mean(0)
        init = np.r_[p[fixed], 5, a, b, 0.16, 0.15, 0.0]
        sol = least_squares(
            joint,
            init,
            args=(0.0,),
            bounds=(np.r_[lo[fixed], lsrc], np.r_[hi[fixed], usrc]),
            x_scale="jac",
            max_nfev=85,
            ftol=1e-5,
        )
        # Free the gas brightness, holding the mass fixed for the independent test.
        if mode == "arc":
            p = full(sol.x[:10])
            u = coords(p, np.array([A, B]))
            trials = [
                np.r_[
                    320, *u.mean(0), 0.21, 0.19, 0.0, 100, *u.mean(0), 0.4, 0.31, 0.0
                ],
                np.r_[280, *u[0], 0.22, 0.23, 0.0, 250, *u[1], 0.25, 0.22, 0.0],
            ]
            light = min(
                [
                    least_squares(
                        lambda l: gas(p, l, 0),
                        q,
                        bounds=(np.tile(lsrc, 2), np.tile(usrc, 2)),
                        max_nfev=75,
                        x_scale="jac",
                        ftol=1.0e-5,
                    )
                    for q in trials
                ],
                key=lambda s: s.cost,
            )
            sols.append((sol.cost, np.r_[sol.x, light.x], sol.success, light.success))
        else:
            bounds = (
                np.r_[lo[fixed], np.tile(lsrc, 3)],
                np.r_[hi[fixed], np.tile(usrc, 3)],
            )
            val = least_squares(
                joint,
                np.r_[init, z[11:]],
                args=(1.0,),
                bounds=bounds,
                x_scale="jac",
                max_nfev=110,
                ftol=1.0e-5,
            )
            sols.append((val.cost, val.x, val.success, val.success))
    cost, z, done, ok = min(sols, key=lambda t: t[0])
    p = full(z[:10])
    m = dict(name=f"{mode}{scale}", mass=p, light=z[16:])
    pred = run((m, False))
    shape = metrics(m)
    ctr = coords(p, B[None, :])
    has = count(p, ctr, "A")[0]

    def rms(x):
        return round(np.sqrt(np.mean(x**2)), 4)

    return dict(
        bcg=scale,
        mode=mode,
        B_in_A=int(has),
        separation=shape["ab"],
        outer=shape["outer"],
        parity=shape["parity"],
        arc_train=rms(arc(p, z[10:16], 0)),
        arc_test=rms(arc(p, z[10:16], 1)),
        gas_test=shape["test_all"],
        spec=pred["test_spec_rms"],
        bright=pred["test_spec_bright"],
        mass_ok=int(done),
        gas_ok=int(ok),
        params=" ".join(map(str, np.r_[p, z[10:]])),
    )


if __name__ == "__main__":
    with ProcessPoolExecutor(3) as pool:
        save(
            "combined.csv",
            list(
                pool.map(
                    task,
                    [
                        (q, b)
                        for q in [1.0, 1.55, 1.75, 2.05, 2.35]
                        for b in ("arc", "both")
                    ],
                )
            ),
        )
