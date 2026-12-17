"""Synchronize the SkyDex attachment list in the local draft."""

from pathlib import Path
import json

folder = Path(__file__).resolve().parents[1] / "skydex" / "findings"
slug = "jwst-j0454-sw"
labels = {
    "verify.py": "Verify published numbers or replay from public MAST inputs",
    "requirements.txt": "Python 3.12 environment for sky cubes",
    "detector-requirements.txt": "Additional packages for detector replay",
    "archive.py": "Fetch the combined cube with byte range validation",
    "ifu.csv": "Combined science array URL, byte range and SHA-256",
    "survey.py": "Signed oxygen doublet search and selection",
    "counts.csv": "Both signs at each selection cut",
    "pairs.csv": "All 21 candidate pairs, including negative peaks",
    "dither.py": "Retrieve individual detector placement cubes",
    "parts.csv": "MAST URLs, timestamps and hashes for all eight cubes",
    "confirm.py": "Line fits in the combined and individual cubes",
    "fits.csv": "Line centers, redshifts, widths and aperture checks",
    "interior.py": "Repeat fits using well-covered exposures",
    "interior.csv": "Interior-only spectral measurements",
    "mask.csv": "Distance to a missing pixel by line and placement",
    "maps.py": "Line maps and translated aperture checks",
    "controls.csv": "Local control scores and aperture counts",
    "spectral_controls.csv": "Displaced spectral window measurements for weak-line tests",
    "measure.py": "Position, aperture fluxes and cosmology",
    "centers.csv": "Sky positions and offsets from the quasar",
    "apertures.csv": "Fluxes across aperture sizes and velocities",
    "scale.csv": "Distance and lookback calculations",
    "atlas.py": "Render the cutout and comparison figure",
    "lines.py": "Spatially weighted spectral extraction",
    "lines.csv": "Weak lines and sensitivity to model widths",
    "repeat.py": "Oxygen ratio and shifted-wavelength controls",
    "doublet.csv": "Per-exposure ratio tests including failures",
    "glare.py": "Fit quasar continuum and test equal-radius comparison apertures",
    "glare.csv": "Line amplitudes against equal-radius controls",
    "rotations.csv": "All tested angles, signed measurements and coverage exclusions",
    "shuffle.py": "Shifted line-pattern diagnostic on both signs",
    "detector.py": "Fetch native detector pixels using wavelength and GWCS",
    "detector.csv": "Calibration versions, byte ranges and hashes",
    "native.py": "Quality masks and leave-one-slice-out tests",
    "native.csv": "Detector residuals, coverage and slice omissions",
}
if set(labels) != {t.name for t in (folder / "code" / slug).iterdir() if t.is_file()}:
    raise ValueError("Attachment list differs")
page = folder / (slug + ".md")
text = page.read_text()
body = "".join(
    "    - {path: findings/code/" + slug + "/" + k + ", label: " + json.dumps(v) + "}\n"
    for k, v in labels.items()
)
page.write_text(
    text.split("  files:\n")[0]
    + "  files:\n"
    + body
    + "credit:\n"
    + text.split("\ncredit:\n")[1]
)
