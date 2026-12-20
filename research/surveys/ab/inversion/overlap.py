"""Ray multiplicity in the measured field and independent gas-bridge test."""

from invert import *
from scipy.spatial import cKDTree
from scipy.ndimage import label


def count(p, target, key):
    # Use nearby inverse starts, then verify each root with the lens equation.
    w, h = np.meshgrid(np.arange(-8, 8.01, 0.05), np.arange(-8, 8.01, 0.05))
    keep = (w + h) / np.sqrt(2) < 0.95 if key == "A" else (w + h) / np.sqrt(2) > 2.05
    grid = np.column_stack([w[keep], h[keep]])
    near = cKDTree(coords(p, grid)).query(target, k=4)[1]
    a = grid[near.reshape(-1)]
    t = np.repeat(target, 4, axis=0)
    for _ in range(12):
        J = jac(p, a)
        f = coords(p, a) - t
        step = np.einsum("nij,nj->ni", np.linalg.pinv(J), f)
        a -= np.clip(step, -0.14, 0.14)
    k = (np.linalg.norm(coords(p, a) - t, axis=1) < 0.002) & (
        np.linalg.norm(a, axis=1) < 7.7
    )
    k &= a.sum(1) / 2**0.5 < 0.95 if key == "A" else a.sum(1) / 2**0.5 > 2.05
    return k.reshape(-1, 4).any(1)


def report():
    for m in load_models():
        p = m["mass"]
        if not np.any(p):
            continue
        for key, mask0, pt in [("B", along > 2.05, B), ("A", along < 0.95, A)]:
            ok = mask0 & fieldmask & (F[0] > 40)
            pts = np.vstack([pt, np.column_stack([x[ok], y[ok]])])
            seen = count(p, coords(p, pts), "A" if key == "B" else "B")
            yield dict(
                model=m["name"],
                emission=key,
                total=ok.sum(),
                counterpart=seen[1:].sum(),
                peak=int(seen[0]),
                flux_fraction=round(np.average(seen[1:], weights=F[0][ok]), 3),
            )


def bridge():
    # Threshold at which both peaks connect on the native 4-connected grid. Holdout tested on fixed training regions.
    for i, tag in enumerate(["first", "last", "combined"]):
        val = F[i]
        lab = []
        for z in range(1, 110):
            L, _ = label((val >= z) & mask)
            ids = [L.flat[np.argmin((x - a) ** 2 + (y - b) ** 2)] for a, b in [A, B]]
            if not ids[0] or ids[0] != ids[1]:
                break
        noise = mad(val[r > 7], scale="normal", nan_policy="omit")
        yield dict(
            sample=tag,
            connected_threshold=z - 1,
            scatter=round(noise, 2),
            contrast=round((z - 1) / noise, 2),
        )


def cut():
    # Apertures on the faint curved feature, exploratory. Velocity from the summed line profile.
    for cx, cy in [
        (-1, -1),
        (-0.5, -2),
        (0.4, -2.3),
        (1.35, -1.9),
        (2.1, -1.25),
        (2.8, -0.52),
        (3.08, 0.27),
        (3.16, 1.15),
        (3.24, 2.0),
        (3.32, 2.8),
        (3.32, 3.6),
        (3.7, 4.4),
        (4.22, 5.2),
    ]:
        m = (x - cx) ** 2 + (y - cy) ** 2 < 0.42**2
        rec = dict(west=cx, north=cy)
        for j in [0, 1]:
            ss = signal[j][:, m].mean(1)
            # Fit local mean with two amplitudes in the physical line-ratio range.
            best = None
            for dv in range(-200, 201, 5):
                c = (
                    np.array([3727.092, 3729.875])
                    * 1.9219
                    / 1.0002756
                    * (1 + dv / 299792.458)
                )
                for width in [1.05, 1.4, 1.8, 2.25]:
                    basis = np.exp(-0.5 * ((v[channels, None] - c) / width) ** 2)
                    for q in [1.0, 1.35, 1.5]:
                        tmp = basis[:, 0] + basis[:, 1] * q
                        t = (ss @ tmp / np.linalg.norm(tmp), dv)
                        if best is None or t > best:
                            best = t
            rec.update({f"flux{j}": round(ss.sum(), 1), f"v{j}": best[1]})
        yield rec


if __name__ == "__main__":
    save("bridge.csv", list(bridge()))
    save("path.csv", list(cut()))
    save("multiple.csv", list(report()))
