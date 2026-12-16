"""Export fitted mass, emissivity and velocity to the independent replay."""

from strength import *


def export():
    for kind, path in [("magnesium", "mg.csv"), ("joint", "combined.csv")]:
        for row in read(path):
            if kind == "joint" and row["mode"] != "both":
                continue
            arr = np.fromstring(row["params"], sep=" ")
            m = dict(name=kind + row["bcg"], mass=arr[:11], light=arr[17:])
            score = run((m, False))
            assert float(row["spec"]) == score["test_spec_rms"]
            yield dict(
                model=kind,
                bcg=row["bcg"],
                mass=" ".join(map(str, m["mass"])),
                light=" ".join(map(str, m["light"])),
                velocity=score["parameters"],
                spec=row["spec"],
            )
    model = next(m for m in read("../inversion/models.csv") if m["model"] == "clumpy")
    alt = next(
        m for m in read("../inversion/kinematic.csv") if m["model"] == "clumpy_two"
    )
    yield dict(
        model="two_flows",
        bcg="",
        mass="",
        light=model["light"],
        velocity=alt["parameters"],
        spec=alt["test_spec_rms"],
    )


if __name__ == "__main__":
    save(base / "lens_cases.csv", list(export()))
