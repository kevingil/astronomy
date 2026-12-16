"""Forward spectral tests with common emissivity maps and one or two smooth rotation fields."""

from invert import *
from scipy.optimize import least_squares
from concurrent.futures import ProcessPoolExecutor


def speed(params, u, v):
    systemic, amp, angle, a, b, core, q = params
    c = np.cos(angle)
    s = np.sin(angle)
    along = c * (u - a) + s * (v - b)
    normal = -s * (u - a) + c * (v - b)
    return systemic + amp * along / np.sqrt(along**2 + (normal / q) ** 2 + core**2)


def fields(model, two):
    u, w = surfaces(model)
    components = [ellipse(block, u, w) for block in model["light"].reshape(-1, 6)]
    if not two:
        return [(u, w, sum(components))]
    return [(u, w, sum(components[i::2])) for i in (0, 1)]


def optimize(block, lens):
    u, w, img = block
    h = F[0] > 40
    a0 = np.array([np.average(t, weights=img) for t in [u, w]])
    scale = 0.35 if lens else 2.0
    bright = (img > 3) & mask

    def residual(p):
        f = gaussian_filter(img * speed(p, u, w), sigma[0])
        return ((f - gblur * U[0]) / np.sqrt(np.maximum(10, gblur)))[sub]

    gblur = gaussian_filter(img, sigma[0])
    sub = bright & h & (gblur > 12)
    bounds = (
        [-160, 0, -12, *list(a0 - 1.75 * scale), 0.03, 0.22],
        [160, 320, 12, *list(a0 + 1.75 * scale), scale * 3, 1.0],
    )

    def find(angle):
        return least_squares(
            residual,
            [0, 135, angle, *a0, 0.5 * scale, 0.7],
            bounds=bounds,
            ftol=0.0001,
            max_nfev=65,
            x_scale="jac",
        )

    return min([find(angle) for angle in [-1.0, 1.5, 3.3]], key=lambda a: a.cost).x


def cube_model(m, two, pars, idx, blur_width=None):
    stack = []
    for (a, b, img), params in zip(fields(m, two), pars):
        shifts = speed(params, a, b)
        rest = np.array([3727.092, 3729.875]) * 1.9219 / 1.0002756
        z = v[channels, None, None]
        da, db = [z - lam * (1 + shifts / 299792.458) for lam in rest]
        h = np.exp(-0.5 * (da / 1.1) ** 2) + 1.35 * np.exp(-0.5 * (db / 1.1) ** 2)
        stack.append(img * h / h.sum(0))
    width = sigma[idx] if blur_width is None else blur_width
    return gaussian_filter(sum(stack), (0, width, width))


def run(job):
    m, two = job
    name = m["name"] + ("_two" if two else "")
    params = [optimize(block, np.any(m["mass"])) for block in fields(m, two)]
    row = dict(model=name)
    bright = fieldmask & (F[0] > 40)
    for idx, tag in enumerate(["train", "test"]):
        z = cube_model(m, two, params, idx)
        vfit = velocity(z.reshape(channels.sum(), -1).T)
        residual = z - signal[idx]
        err = abs(vfit - U[idx])
        for sub, label in [
            (bright, "all"),
            (bright & sideA, "A"),
            (bright & ~sideA, "B"),
        ]:
            row[tag + "_velocity_" + label] = round(np.median(err[sub]), 2)
        row[tag + "_spec_rms"] = round(np.sqrt((residual[:, mask] ** 2).mean()), 3)
        row[tag + "_spec_bright"] = round(np.sqrt((residual[:, bright] ** 2).mean()), 3)
        if idx:
            np.savez(str(scratch) + "/j41kin-" + name + ".npz", model=z, vel=vfit)
    row["parameters"] = " ".join(map(str, np.array(params).ravel()))
    print(
        name,
        row["test_velocity_all"],
        row["test_spec_rms"],
        row["test_spec_bright"],
        flush=True,
    )
    return row


if __name__ == "__main__":
    jobs = [(m, False) for m in load_models()] + [
        (m, True) for m in load_models() if m["name"] in ("pair", "disk2", "clumpy")
    ]
    with ProcessPoolExecutor(3) as pool:
        save("kinematic.csv", list(pool.map(run, jobs)))
