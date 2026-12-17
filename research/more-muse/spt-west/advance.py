"""Prepare spectral tiles in reverse order as an optional parallel pass."""
from gather import *
import runpy,tempfile
worker=runpy.run_path('../lrd2/stream.py')
for k in [8550,7800]:
    for j in early[::-1]:
        with tempfile.TemporaryDirectory(dir=dest) as tmp:
            cubes.folder=Path(tmp)
            worker['align'].dest=cubes.folder
            worker['process']((j,k))
