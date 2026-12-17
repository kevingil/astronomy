"""Optional replay from the ESO SODA products. Downloads 16 large cutouts sequentially."""
import argparse
import hashlib
import io
from pathlib import Path

import numpy as np
import requests
from astropy.io import fits
from astropy.wcs import WCS
from verify import HERE, REST, Z, reduce, rows
from controls import control_maps


def extract(r, cache):
    path = cache / (r['block'] + '-' + r['start'] + '.fits')
    if not path.exists():
        response = requests.get(r['url'],timeout=180)
        response.raise_for_status()
        with fits.open(io.BytesIO(response.content)) as hd:
            assert hashlib.sha256(hd['DATA'].data.tobytes()).hexdigest() == r['science']
        path.write_bytes(response.content)
    with fits.open(path) as hd:
        h = hd[0].header
        assert ' '.join(h[k] for k in h if k.startswith('PROV')) == r['raw']
        data = hd['DATA'].data
        assert hashlib.sha256(data.tobytes()).hexdigest() == r['science']
        w = WCS(hd['DATA'].header)
        assert w.wcs.ctype[2] == 'AWAV'
        wave = w.spectral.pixel_to_world_values(np.arange(len(data)))*1e10
        cw = WCS(w.celestial.to_header())
        assert np.allclose(cw.pixel_scale_matrix*3600,np.diag([-.2,.2]))
        pos = np.array(cw.all_world2pix(62.814926,-48.315190,0))
        pos += np.array([140,-28]) - [float(r['dx']),float(r['dy'])]
        x,y = np.rint(pos).astype(int)
        assert np.allclose(([x-8,y-10]-pos)*.2,[float(r['x0']),float(r['y0'])],atol=.0003)
        return wave, data[:,y-10:y+7,x-8:x+9].copy()


def replay(j, cache):
    inputs = {int(r['start']):r for r in rows('inputs.csv') if int(r['j']) == j}
    bands = {b:extract(r,cache) for b,r in inputs.items()}
    values = []
    for i,(rest,band) in enumerate(zip(REST,[4800,6375,6375,6600,8625])):
        w, a = bands[band]
        idx = np.argmin(abs(w-rest*(1+Z)))
        for k in range(idx-16,idx+17):
            values.append([i,round(w[k],6),*[float('%.5g'%v) for v in a[k].ravel()]])
    expected = np.loadtxt(HERE/"controls.csv",delimiter=",",skiprows=1)[5*j:5*j+5]
    np.testing.assert_allclose(control_maps(np.array(values)),expected,rtol=1e-7,atol=1e-6)
    return reduce(j,np.array(values))


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('cache',type=Path)
    parser.add_argument('--block',type=int,choices=range(4))
    args = parser.parse_args()
    args.cache.mkdir(parents=True,exist_ok=True)
    table = np.loadtxt(HERE/'measurements.csv',delimiter=',',skiprows=1)
    for j in range(4) if args.block is None else [args.block]:
        np.testing.assert_allclose(replay(j,args.cache),table[table[:,0]==j],rtol=1e-7,atol=1e-6)
        print('Matched block',j,flush=True)
