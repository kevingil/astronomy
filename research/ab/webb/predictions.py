"""Observed frequencies at prior z, compared with nominal archive bounds only."""

from common import *
import re


def run():
    rows = []
    bands = {
        field: [
            (float(a), float(b))
            for a, b in re.findall(
                r"\[([\d.]+)\.\.([\d.]+)GHz",
                read("radio-" + field)[0]["frequency_support"],
            )
        ]
        for field in fields
    }
    transitions = {
        f"CO{j}-{j - 1}": v
        for j, v in enumerate(
            [115.271201, 230.538, 345.79599, 461.04077, 576.26793, 691.47308, 806.6518],
            1,
        )
    }
    transitions.update(CI10=492.16065, CI21=809.34197)
    for r in read("catalog"):
        if not r["z_spec"]:
            continue
        z = float(r["z_spec"])
        for k, v in transitions.items():
            nu = v / (1 + z)
            if not 94 < nu < 112:
                continue
            margin = max(min(nu - a, b - nu) for a, b in bands[r["field"]])
            rows.append(
                dict(
                    **r,
                    transition=k,
                    rest_GHz=v,
                    obs_GHz=round(nu, 6),
                    in_band=margin > 0,
                    edge_MHz=round(margin * 1000, 1),
                )
            )
    save("predictions", rows)
    for r in rows:
        if float(r["r"]) < 23 and (r["in_band"] or float(r["r"]) < 0.3):
            print(
                r["field"],
                r["catalog"],
                r["id"],
                r["r"],
                r["z_spec"],
                r["transition"],
                r["obs_GHz"],
                r["edge_MHz"],
            )


if __name__ == "__main__":
    run()
