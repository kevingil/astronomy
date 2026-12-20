"""Score velocity profiles on each later night, independent of the flux normalization."""

from kinematics import *


def scores():
    models = {m["name"]: m for m in load_models()}
    bright = fieldmask & (F[0] > 40)
    for row in read("kinematic.csv"):
        name = row["model"]
        two = name.endswith("_two")
        model = models[name.removesuffix("_two")]
        pars = np.fromstring(row["parameters"], sep=" ").reshape(-1, 7)
        for block, night in [(2, 24), (3, 25)]:
            observed = d["D"][block, channels][:, bright]
            for factor in [0.82, 1.0, 1.18]:
                width = ps[block] / 0.2 / 2.35482 * factor
                pred = cube_model(model, two, pars, 1, blur_width=width)[:, bright]
                norm = np.linalg.norm(pred, axis=0)
                unit = pred / np.maximum(norm, 1.0e-30)
                scaled = unit * np.maximum(0, (unit * observed).sum(0))
                row2 = dict(
                    model=name, night=night, psf_factor=factor, pixels=bright.sum()
                )
                for key, q in [("full", pred), ("profile", scaled)]:
                    resid = q - observed
                    row2[key] = round(np.sqrt(np.mean(resid**2)), 5)
                    for sub, label in [(sideA, "A"), (~sideA, "B")]:
                        row2[key + "_" + label] = round(
                            np.sqrt(np.mean(resid[:, sub[bright]] ** 2)), 5
                        )
                yield row2


if __name__ == "__main__":
    save("nights.csv", list(scores()))
