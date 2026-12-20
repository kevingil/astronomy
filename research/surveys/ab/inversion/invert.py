"""Independent masked source inversions, followed by opposite-side prediction."""

from fit import *
from scipy import sparse as sp
from scipy.sparse.linalg import splu
from scipy.stats import median_abs_deviation as mad
from functools import lru_cache
from field import extract

v = d["v"]
channels = abs(v - 7163.6) < 10
signal = d["avg"][:, channels]
N = 39
axis = np.arange(N) - (N - 1) / 2


@lru_cache(None)
def blur(sigma):
    def mat(n):
        v = np.arange(n)
        h = np.exp(-0.5 * ((v[:, None] - v[None, :]) / sigma) ** 2)
        h[h < 0.002] = 0
        return sp.csr_matrix(h / h.sum(1, keepdims=True))

    return sp.kron(mat(x.shape[0]), mat(x.shape[1]), format="csr")


def mapping(p, step=0.09):
    origin = coords(p, np.array([A, B])).mean(0)
    M = sp.csr_matrix((x.size, N * N))
    for a in [-0.05, 0.05]:
        for b in [-0.05, 0.05]:
            u, w = (
                np.array(ray(p, x.ravel() + a, y.ravel() + b)) - origin[:, None]
            ) / step + axis[-1]
            i = np.floor(u).astype(int)
            j = np.floor(w).astype(int)
            for dx in [0, 1]:
                for dy in [0, 1]:
                    weight = (1 - abs(u - i - dx)) * (1 - abs(w - j - dy)) * 0.25
                    sl = (i + dx >= 0) & (i + dx < N) & (j + dy >= 0) & (j + dy < N)
                    M += sp.csr_matrix(
                        (weight[sl], (np.flatnonzero(sl), ((j + dy) * N + i + dx)[sl])),
                        shape=M.shape,
                    )
    return M, origin


def solution(design, target, lam):
    # Penalize adjacent differences; no positivity prior. Negative residuals remain visible.
    grad = sp.diags([-np.ones(N - 1), np.ones(N - 1)], [0, 1], shape=(N - 1, N))
    Q = grad.T @ grad
    prior = sp.kronsum(Q, Q) + 0.025 * sp.eye(N * N)
    H = design.T @ design + lam * prior
    return splu(H.tocsc()).solve(np.ascontiguousarray(design.T @ target))


def velocity(f):
    t = f.T.reshape(1, len(f.T), *x.shape)
    return extract(v[channels], t)[1][0]


def trial(
    p, name, step=0.09, lam=0.75, seeing=1.0, swap=False, margin=0.55, store=False
):
    m, origin = mapping(p, step)
    train, valid = (1, 0) if swap else (0, 1)
    s1, s2 = sigma[[train, valid]] * seeing
    P = blur(s1) @ m
    R = blur(s2) @ m
    rows = []
    res = {}
    cut = {"A": mask & (along < 1.5 - margin), "B": mask & (along > 1.5 + margin)}
    for key, key2 in [("A", "B"), ("B", "A")]:
        use = cut[key].ravel()
        L = P[use]
        data = signal[train].reshape(channels.sum(), -1).T[use]
        src = solution(L, data, lam)
        if not np.isfinite(src).all():
            raise ValueError("Check gaps")
        pred = R @ src
        coverage = np.asarray(L.sum(axis=0)).ravel()
        support = (R @ (coverage > 0.32).astype(float)).reshape(x.shape)
        V = velocity(pred)
        test = pred.sum(1).reshape(x.shape)
        area = cut[key2] & fieldmask
        bright = area & (F[train] > 40)
        shared = bright & (support > 0.6)
        good = shared & (test > 25)
        sn = src.sum(1).reshape(N, N)
        res[key] = sn
        res[key + "cov"] = coverage.reshape(N, N)
        res[key + "pred"] = test
        res[key + "vel"] = V
        res[key + "support"] = support

        def err(sub):
            return (
                round(float(np.sqrt(np.mean((test[sub] - F[valid][sub]) ** 2))), 2)
                if sub.any()
                else ""
            )

        dv = abs(V[good] - U[valid][good])
        rows.append(
            dict(
                model=name,
                step=step,
                reg=lam,
                seeing=seeing,
                swap=int(swap),
                margin=margin,
                source=key,
                target=key2,
                bright=int(bright.sum()),
                covered=int(shared.sum()),
                predicted=int(good.sum()),
                fraction=round(good.sum() / bright.sum(), 3),
                brightness_rms=err(shared),
                rms_bright=err(bright),
                rms_area=err(area),
                median_abs_dv=round(np.median(dv), 1) if len(dv) else "",
                within30=int(np.sum(dv <= 30)),
            )
        )
    common = (res["Acov"] > 0.32) & (res["Bcov"] > 0.32)
    both = common & ((res["A"] > 40) | (res["B"] > 40))
    for z in rows:
        z.update(
            overlap_cells=int(both.sum()),
            source_correlation=round(
                np.corrcoef(res["A"][both], res["B"][both])[0, 1], 3
            )
            if both.sum() > 2
            else "",
        )
    if store:
        np.savez(str(scratch) + "/j41-" + name + ".npz", **res, origin=origin)
    return rows


if __name__ == "__main__":
    rows = []
    for s in load_models():
        name = s["name"]
        if not np.any(s["mass"]):
            continue
        p = s["mass"]
        for opts in [
            dict(store=True),
            dict(swap=True),
            dict(seeing=1.18),
            dict(seeing=0.82),
            dict(lam=0.22),
            dict(lam=2.0),
            dict(step=0.075),
            dict(step=0.115),
            dict(margin=1.0),
        ]:
            rows += trial(p, name, **opts)
            if "store" in opts:
                print(
                    name,
                    [
                        (t["fraction"], t["median_abs_dv"], t["source_correlation"])
                        for t in rows[-2:]
                    ],
                    flush=True,
                )
        save("opposite.csv", rows)
