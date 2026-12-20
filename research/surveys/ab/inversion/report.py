"""Build a portable offline viewer from the checked-in figures and tables."""

import base64
import csv
from pathlib import Path
import statistics
import sys

here = Path(__file__).resolve().parent


def rows(name):
    with (here / (name + ".csv")).open() as f:
        return list(csv.DictReader(f))


views = {
    "extended": (
        "Flexible lens",
        "A could show just part of the source seen in B. The lens does not send B’s brightest point to A. The reconstructed peaks lie closer than the estimated resolution.",
    ),
    "strongmass": (
        "Heavier galaxies",
        "Increasing the assumed mass of the central and neighboring galaxies gives B’s peak an extra image on A’s side. The two brightest points still map to different locations.",
    ),
    "tied": (
        "Force a match",
        "Here the fit explicitly requires both peaks to trace almost the same point. The apparent alignment comes at the cost of a worse prediction of the later spectra.",
    ),
    "outer": (
        "Outer arc only",
        "Only the outer arc and mass assumptions constrain the lens. The two reconstructions agree poorly. More independent constraints on the mass would make this a stronger test.",
    ),
    "velocity": (
        "Gas motion",
        "The two sets of observing nights trace the same dip in velocity. The gas could lie along a distorted arc, in one extended system or between interacting galaxies.",
    ),
}


def panel(key, title, note):
    image = base64.b64encode((here / (key + ".png")).read_bytes()).decode()
    desc = (
        "Oxygen velocity along a curved path from A through B on two pairs of nights."
        if key == "velocity"
        else "The sky at left and two conditional views of the ionized gas reconstructed separately from A and B."
    )
    s = f'<section id="{key}" {"" if key == "extended" else "hidden"}><img src="data:image/png;base64,{image}" alt="{desc}"><p class="call">{note}</p>'
    if key != "velocity":
        a, b = [r for r in rows("opposite") if r["model"] == key][:2]
        med = statistics.median(
            float(r["correlation"])
            for r in rows("controls")
            if r["model"] == key and r["input"] == "clumpy_two"
        )
        mult = next(
            r for r in rows("multiple") if r["model"] == key and r["emission"] == "B"
        )
        s += f"""<div class="grid"><div><b>{float(mult["flux_fraction"]):.0%}</b>of bright B flux with a possible image on A’s side</div><div><b>{a["predicted"]} / {a["bright"]}</b>bright B samples predicted from A</div><div><b>{b["predicted"]} / {b["bright"]}</b>bright A samples predicted from B</div><div><b>{a["source_correlation"]} · {med:.3f}</b>map correlation · simulated control without duplicates</div></div>
        <details><summary>How to read this test</summary><p>Only {a["covered"]} of {a["bright"]} bright B samples and {b["covered"]} of {b["bright"]} bright A samples have enough coverage for comparison. The counts show where a prediction exceeded the fixed brightness threshold. The samples overlap at telescope resolution. The first percentage uses geometric ray tracing weighted by measured flux. None of these numbers is a probability.</p>
        <p>In each model, A and B supply disjoint sets of pixels. Both reconstructions use the same lens, the same grid and a smoothing penalty. Gray areas have too little coverage. The control uses 12 noise realizations of a fitted four-clump sky without repeated images. It tests how easily similar shapes arise under this particular lens.</p></details>"""
    return s + "</section>"


def render():
    nav = "".join(
        f'<button aria-controls="{k}" aria-pressed="{str(k == "extended").lower()}">{t}</button>'
        for k, (t, _) in views.items()
    )
    panels = "".join(panel(k, *v) for k, v in views.items())
    rms = {r["model"]: r["test_spec_rms"] for r in rows("kinematic")}
    scores = "".join(
        f"<tr><td>{title}</td><td>{rms[k]}</td></tr>"
        for k, title in [
            ("clumpy_two", "Two independent velocity fields, four clumps"),
            ("strongmass", "One lensed source, heavier galaxies"),
            ("extended", "One lensed source, flexible lens"),
            ("tied", "One lensed source, forced peak match"),
            ("clumpy", "One smooth velocity field, four clumps"),
            ("single", "One smooth velocity field, one light peak"),
        ]
    )
    return (
        """<!doctype html><html lang="en"><meta charset="utf-8"><meta name="viewport" content="width=device-width,initial-scale=1">
<title>SPT J0411 · Testing the counterimage</title>
<style>
*{box-sizing:border-box}body{background:#08131f;color:#f3f3e9;font:17px/1.5 system-ui;margin:auto;width:min(1180px,94vw);padding:32px 0 55px}
nav{display:flex;flex-wrap:wrap;gap:8px}button{font:inherit;background:#152738;border:1px solid #385062;border-radius:6px;padding:8px 14px;color:#e7efee;cursor:pointer}button[aria-pressed=true]{background:#62e5dc;color:#08131f}img{width:100%;display:block;margin:14px auto}
p,details,.grid{color:#b8cbd9}p{max-width:86ch}.call{border-left:3px solid #ffd286;padding:0 18px;font-size:1.13em;color:#fff}
.grid{display:grid;grid-template-columns:repeat(auto-fit,minmax(min(100%,214px),1fr));gap:16px;padding:16px 0 22px;font-size:.94em}
b{display:block;font-size:1.6em;color:#62e5dc;font-weight:550;font-variant-numeric:tabular-nums}
summary,a{color:#62e5dc;cursor:pointer}h1{font-size:clamp(1.65em,3vw,2.4em);margin:0}h2{margin-top:32px}
table{border-collapse:collapse;width:min(100%,790px)}td,th{padding:7px 0;border-bottom:1px solid #294352;text-align:left}th:last-child,td:last-child{text-align:right;color:#ffd286;font-variant-numeric:tabular-nums}footer{margin-top:34px;font-size:.88em;color:#a6bbc6}
</style>
<main><h1>SPT J0411 · Is the galaxy repeated?</h1><p>Two patches of ionized gas share a redshift near 0.922. The evidence allows partial duplication by gravitational lensing. We still cannot assign the two peaks to one galaxy. Switch models to see what changes.</p>
<nav aria-label="Choose a lens or inspect velocities">"""
        + nav
        + "</nav>"
        + panels
        + """
<h2>Which model predicts the later spectra?</h2><p>Lower values mean smaller errors in the oxygen spectra across the field. The two best scores differ by less than 1%. A model with two gas flows can describe an irregular galaxy or a pair. The scores alone cannot tell us how many galaxies there are.</p>
<table><thead><tr><th>Model</th><th>RMS error</th></tr></thead><tbody>"""
        + scores
        + """</tbody></table>
<p>We fitted 21–22 October 2025 and scored 24–25 October. All four nights were previously inspected. The models have different numbers of adjustable parameters. The errors are in native cube units and include correlated noise.</p>
<footer>ESO VLT/MUSE · [O II] · SPT-CL J0411−4819 · Planck18 cosmology<br>Prior context &nbsp; <a href="https://arxiv.org/pdf/2503.15330v1#page=10">Euclid Q1, Fig. 8b</a> &nbsp; <a href="https://arxiv.org/pdf/2611.15891#page=4">Euclid DR1, Fig. 1</a></footer></main>
<script>
const buttons=document.querySelectorAll('button');
for(const b of buttons)b.addEventListener('click',()=>{
  for(const t of buttons){
    t.setAttribute('aria-pressed',String(t===b));
    document.getElementById(t.getAttribute('aria-controls')).hidden=t!==b;
  }
});
</script></html>"""
    )


if __name__ == "__main__":
    Path(sys.argv[1]).write_text(render(), encoding="utf-8")
