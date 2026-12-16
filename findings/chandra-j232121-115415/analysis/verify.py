"""Reproduce the X-ray and optical association in a new directory."""

import subprocess
import sys
from pathlib import Path

code = Path(__file__).resolve().parent
work = Path("chandra-j232121-verify")
work.mkdir(exist_ok=False)
for script in ["analyze", "optical", "pair", "controls", "motion", "plot"]:
    subprocess.run([sys.executable, str(code / (script + ".py"))], check=True, cwd=work)
for name in ["observations.csv", "peaks.csv"]:
    if (work / name).read_bytes().replace(b"\r\n", b"\n") != (
        code / name
    ).read_bytes().replace(b"\r\n", b"\n"):
        raise ValueError(f"Review numeric or formatting differences in {name}")
print("Reproduced both count tables. See", work / "events.png")
