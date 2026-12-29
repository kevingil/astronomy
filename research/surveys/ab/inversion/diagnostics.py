"""Spatial, spectral and counterimage controls. Do not use these outputs in the mass fit."""

from invert import *
from field import sl


def shared():
    models = load_models()
    for m in models:
        if not np.any(m["mass"]):
            continue
        p = m["mass"]
        src = np.load(str(scratch) + "/j41-" + m["name"] + ".npz")
        M, origin = mapping(p)
        # Resolution test using a single occupied grid cell between the two reconstructed peaks.
        design = blur(sigma[0]) @ M
        row = dict(model=m["name"])
        pk = []
        for key, sub in [("A", along < 0.95), ("B", along > 2.05)]:
            L = design[(mask & sub).ravel()]
            Z = solution(L, L[:, [N * N // 2]].toarray(), 0.75).reshape(N, N)
            sel = src[key + "cov"] > 0.32
            z = np.where(sel, src[key], -np.inf)
            j, i = np.unravel_index(z.argmax(), z.shape)
            pk.append(0.09 * np.array([axis[i], axis[j]]))
            row[key + "_west"] = round(pk[-1][0], 3)
            row[key + "_north"] = round(pk[-1][1], 3)
            row[key + "_resolution_area_arcsec2"] = round(
                np.sum(Z > max(1.0e-8, 0.5 * Z.max())) * 0.09**2, 4
            )
            if Z.max() < 1.0e-8:
                row[key + "_resolution_area_arcsec2"] = ""
                row[key + "_res_width"] = ""
            else:
                row[key + "_res_width"] = round(
                    0.09 * np.sum(Z[N // 2] > 0.5 * Z.max()), 3
                )
        row["offset_arcsec"] = round(np.linalg.norm(pk[0] - pk[1]), 4)
        # Where would images of B's bright knot appear under this model?
        u, w = ray(p, x, y)
        pred = gaussian_filter(make(m["light"], u, w), sigma[1])
        far = (r > 7.7) & (r < 9.0)
        row["outside_fit_max"] = round(pred[far].max(), 2)
        row["outside_fit_at_max"] = round(F[1][far][np.argmax(pred[far])], 2)
        target = coords(p, B[None, :])[0]
        sol = []

        def fun(a):
            return np.sum((coords(p, a[None, :])[0] - target) ** 2)

        from scipy.optimize import root

        for pt in (
            np.array(np.meshgrid(np.arange(-8, 9, 2), np.arange(-8, 9, 2)))
            .reshape(2, -1)
            .T
        ):
            q = root(lambda a: coords(p, a[None, :])[0] - target, pt).x
            if fun(q) < 1e-10 and all(np.linalg.norm(q - k) > 0.015 for k in sol):
                sol.append(q)
        row["roots_for_B"] = len(sol)
        row["roots_west_north"] = " | ".join("%.2f %.2f" % tuple(pos) for pos in sol)
        yield row


def other():
    # Use the measured line center and fixed windows, no velocity refit in the hydrogen maps.
    for k, rest in [("Hb", 4862.68), ("Hg", 4341.68)]:
        c = rest * 1.9219 / 1.0002756
        D, v, seeing = cube(k, c)
        a = D[:, :, sl[0], sl[1]]
        h = np.nanmean(a[:, abs(v - c) < 4.0].sum(axis=1), axis=0)
        # Spatial background at the same wavelength.
        h = gaussian_filter(np.nan_to_num(h), 1.3)
        ctrl = (r > 6) & (r < 8)
        h = (h - np.median(h[ctrl])) / mad(h[ctrl], scale="normal")
        np.save(str(scratch) + "/j41-" + k + ".npy", h)
        for label, pt in zip("AB", [A, B]):
            near = np.hypot(x - pt[0], y - pt[1])
            pk = np.unravel_index(np.argmax(np.where(near < 1.25, h, -100)), h.shape)
            yield dict(
                line=k,
                region=label,
                air=round(c, 3),
                at_peak=round(h[np.unravel_index(near.argmin(), h.shape)], 2),
                local_max=round(h[pk], 2),
                offset=round(near[pk], 2),
                field_max=round(h[mask].max(), 2),
                field_min=round(h[mask].min(), 2),
            )


if __name__ == "__main__":
    save("geometry.csv", list(shared()))
    save("hydrogen.csv", list(other()))
