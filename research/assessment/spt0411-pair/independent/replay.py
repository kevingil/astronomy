"""Verify and replay independent Euclid DR1 spectra without retaining the large FITS files."""
import csv
import hashlib
from pathlib import Path
import subprocess
import sys
from tempfile import TemporaryDirectory
import requests
import numpy as np

root=Path(__file__).resolve().parent
products={'sir13553','sir4596'}
with (root/'queries.csv').open() as f:
    full={r['product']:r for r in csv.DictReader(f) if r['product'] in products}
assert set(full)==products
with TemporaryDirectory() as td:
    for key,r in full.items():
        assert r['url'].startswith('https://irsacloud.ipac.caltech.edu/ibe/data/euclid/')
        dst=Path(td)/key
        with requests.get(r['url'],stream=True,timeout=180) as reply:
            reply.raise_for_status()
            with dst.open('wb') as f:
                for part in reply.iter_content(1024*1024):
                    f.write(part)
        with dst.open('rb') as f:
            assert hashlib.file_digest(f,'sha256').hexdigest()==r['sha256']
    for script in ('extract.py','dither.py','infrared.py','audit.py'):
        subprocess.run([sys.executable,str(root/script)],cwd=td,check=True)
    for name in ['wide','deep','dithers','line_check','robustness']:
        def read(folder):
            with (Path(folder)/(name+'.csv')).open() as f:
                return list(csv.DictReader(f))
        orig,new=read(root),read(td)
        assert len(orig)==len(new)>0
        for a,b in zip(orig,new):
            assert a.keys()==b.keys()
            for key in a:
                if a[key]!=b[key]:
                    np.testing.assert_allclose(float(a[key]),float(b[key]),rtol=1e-6,atol=1e-7,equal_nan=True)
        print('Verified',name)
