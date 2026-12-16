"""Run lens inversions on known synthetic maps with and without counterimages."""

from invert import *
from scipy.ndimage import gaussian_filter


def check(m, m2, seed=41):
    p = m["mass"]
    M, origin = mapping(p)
    L = blur(sigma[0]) @ M
    R = blur(sigma[1]) @ M
    # Add independent sky patches approximated using noise from blank spatial samples.
    rng = np.random.default_rng(seed)
    src = make(m["light"], *surfaces(m))
    other = make(m2["light"], *surfaces(m2))
    ns = 12
    draws = rng.normal(size=(ns * 2,) + x.shape)
    draws = gaussian_filter(draws, (0, 0.75, 0.75))
    draws *= mad(F[0, r > 7], scale="normal") / draws.std()
    test = np.array([gaussian_filter(img, sigma[0]) for img in [src, other]])
    samples = np.repeat(test, ns, axis=0) + draws
    columns = samples.reshape(2 * ns, -1).T
    out = {}
    for key, area in [("A", along < 0.95), ("B", along > 2.05)]:
        use = (area & mask).ravel()
        mat = L[use]
        S = solution(mat, columns[use], 0.75)
        seen = np.asarray(mat.sum(0)).ravel() > 0.32
        out[key] = (S, seen, R @ S, (R @ seen.astype(float)).reshape(x.shape) > 0.6)
    both = out["A"][1] & out["B"][1]
    for i in range(ns * 2):
        a, b = out["A"][0][:, i], out["B"][0][:, i]
        good = both & ((a > 40) | (b > 40))
        c = np.corrcoef(a[good], b[good])[0, 1]
        row = dict(
            model=m["name"],
            input=["lens", "clumpy_two"][i // ns],
            draw=i % ns,
            correlation=round(c, 4),
        )
        for k, area in [("B", along < 0.95), ("A", along > 2.05)]:
            target = area & fieldmask & (samples[i] > 40)
            predicted = out[k][2][:, i].reshape(x.shape)
            row[k + "_predicts_other"] = round(
                np.mean((predicted[target] > 25) & out[k][3][target]), 3
            )
        yield row


if __name__ == "__main__":
    models = load_models()
    rows = []
    for m in models:
        if m["name"] in ("outer", "extended", "strongmass", "tied"):
            a = list(check(m, models[-1]))
            rows += a
            for group in (a[:12], a[12:]):
                print(
                    m["name"],
                    group[0]["input"],
                    [
                        round(float(np.median([t[k] for t in group])), 3)
                        for k in list(a[0])[3:]
                    ],
                )
    save("controls.csv", rows)
