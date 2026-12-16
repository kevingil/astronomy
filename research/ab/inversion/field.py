from data import *
from scipy.ndimage import gaussian_filter
from scipy.stats import median_abs_deviation as mad

sl = np.s_[60:150, 94:181]
x = X[sl]
y = Y[sl]
r = np.hypot(x, y)
along = (x + y) / np.sqrt(2)
across = (y - x) / np.sqrt(2)
# Split on the sky in advance of any inversion.
sideA = along < 1.5


def extract(v, D):
    # Integrated doublet signal and fitted velocity via a small line-template library.
    keep = abs(v - 7163.6) < 10
    s = D[:, keep]
    total = s.sum(1)
    signal = s.reshape(len(s), s.shape[1], -1)
    lib = []
    params = []
    for z in np.arange(-180, 181, 5):
        for w in [1.05, 1.4, 1.8, 2.25]:
            for q in [1.0, 1.35, 1.5]:
                a, b = (np.array([3727.092, 3729.875]) * 1.9219 / 1.0002756) * (
                    1 + z / 299792.458
                )
                h = np.exp(-0.5 * ((v[keep] - a) / w) ** 2) + q * np.exp(
                    -0.5 * ((v[keep] - b) / w) ** 2
                )
                lib.append(h / np.linalg.norm(h))
                params.append([z, w, q])
    index = np.argmax(np.array(lib) @ signal, axis=1)
    pars = np.array(params)[index].reshape(len(s), *x.shape, 3)
    return total, pars[..., 0], pars[..., 1]


def build():
    D, v, ps = cube()
    D = D[:, :, sl[0], sl[1]]
    # Inspect relative block brightness on the same footprint across all spatial hypotheses.
    area = r < 7
    flux = D[:, abs(v - 7163.6) < 10].sum(1)[:, area].sum(1)
    scale = flux / np.mean(flux)
    print("scale", scale)
    # Avoid estimating validation scaling from the target. Leave data in native units.
    avg = np.array([D[:2].mean(0), D[2:].mean(0), D.mean(0)])
    F, U, S = extract(v, avg)
    print(
        "sky rms",
        mad(F[:, r > 7], axis=1, scale="normal", nan_policy="omit"),
        "field max",
        F[:, area].max(1),
    )
    np.savez(str(scratch) + "/j41line.npz", v=v, D=D, avg=avg, F=F, U=U, S=S, ps=ps)


if __name__ == "__main__":
    build()
    import matplotlib.pyplot as plt

    d = np.load(str(scratch) + "/j41line.npz")
    fig, axes = plt.subplots(1, 3, figsize=(11, 4))
    for ax, k, cm, lo, hi in zip(
        axes, "FUS", ["inferno", "RdBu_r", "viridis"], [0, -110, 1], [230, 110, 2.25]
    ):
        f = d[k][2]
        ax.imshow(
            np.where((d["F"][2] > 23) | (k == "F"), f, np.nan),
            extent=(x.min() - 0.1, x.max() + 0.1, y.min() - 0.1, y.max() + 0.1),
            origin="lower",
            cmap=cm,
            vmin=lo,
            vmax=hi,
        )
        ax.set(xlim=(-4, 7), ylim=(-4, 7))
        ax.contour(
            x, y, d["F"][2], levels=[30, 65, 120], colors="#888888", linewidths=0.5
        )
        ax.plot([0], [0], "k+")
    plt.tight_layout()
    plt.savefig(scratch / "rmaps.png")
