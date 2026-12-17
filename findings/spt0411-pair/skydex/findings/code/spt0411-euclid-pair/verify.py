"""Reproduce the optical-position test from derived spectra and line maps."""
import csv
from pathlib import Path

import numpy as np
from scipy.optimize import curve_fit

HERE = Path(__file__).resolve().parent
LINES = ['OII', 'Hb', 'OIII4959', 'OIII5007', 'Ha']
REST = np.array([3727.42, 4861.33, 4958.91, 5006.84, 6562.80])
Z = 0.32047


def rows(name):
    with (HERE / name).open() as handle:
        return list(csv.DictReader(handle))


def vacuum(a):
    v = a
    for _ in range(4):
        s = (1e4/v)**2
        v = a * (1.0000834254 + .02406147/(130-s) + .00015998/(38.9-s))
    return v


def positions():
    # Local west, north in arcseconds from search grid point 17.
    return np.array([[(62.80323031-float(r['ALPHA_J2000']))*3600*np.cos(np.deg2rad(48.316745)),
                      (float(r['DELTA_J2000'])+48.31674496)*3600] for r in rows('optical.csv')])


def grid(j):
    row = next(r for r in rows('inputs.csv') if int(r['j']) == j)
    return np.array(np.meshgrid(*[float(row[k])+.2*np.arange(17) for k in ['x0','y0']])).reshape(2,-1).T


def reduce(j, values):
    # Linear continuum per spatial pixel. Preserve signed residuals.
    out = []
    x, y = grid(j).T
    for i, rest in enumerate(REST):
        raw = values[values[:,0] == i, 1:]
        wav, data = raw[:,0], raw[:,1:]
        offset = wav-rest*(1+Z)
        window = np.abs(offset) < (5 if i == 0 else 3.5)
        side = (np.abs(offset) > 9) & (np.abs(offset) < 19)
        design = np.stack([np.ones_like(offset), offset], axis=1)
        signal = data-design@np.linalg.lstsq(design[side], data[side], rcond=None)[0]
        p, q = positions()
        # Joint fixed-width fit plus tilted sky at every wavelength.
        def profile(pos):
            return np.exp(-((x-pos[0])**2+(y-pos[1])**2)/(2*.38**2))
        pair = np.stack([profile(p),profile(q),x,y,np.ones_like(x)],axis=1)
        spectra = np.linalg.lstsq(pair,signal.T,rcond=None)[0][:2]
        out.append(np.r_[j,i,signal[window].sum(axis=0),wav,spectra.ravel()])
    return np.array(out)


def residuals(j, image):
    # Equal model flexibility at each position. Vary Gaussian sigma and
    # registration separately. Compare the least favorable cross-position ratio.
    xy = grid(j)
    Q = np.linalg.qr(np.c_[np.ones(len(xy)),xy])[0]
    def project(a):
        return a-(a@Q)@Q.T
    image = project(image)
    phi = np.arange(16)*np.pi/8
    shifts = np.vstack([[0.,0.],.12*np.stack([np.cos(phi),np.sin(phi)],axis=1)])
    def loss(center):
        r2 = ((xy-center-shifts[:,None])**2).sum(axis=2)
        sigma = np.arange(.20,1.01,.02)
        profiles = project(np.exp(-.5*r2[:,None,:]/sigma[None,:,None]**2))
        power = np.maximum(profiles@image,0)**2/(profiles**2).sum(axis=2)
        return image@image - power.max(axis=1)
    faint, bright = map(loss,positions())
    return faint[0]/bright[0], faint.max()/bright.min()


def measure(table):
    for row in table:
        j, i = map(int,row[:2])
        image = row[2:291]
        wav, faint, bright = row[291:].reshape(3,33)
        nominal, worst = residuals(j, image)
        # Leave the blended [O II] pair out of single-line redshift fits.
        z = np.nan
        if i:
            def model(w, amp, mu, sigma, bg):
                return bg+amp*np.exp(-.5*((w-mu)/sigma)**2)
            c = REST[i]*(1+Z)
            pars,_ = curve_fit(model,wav,faint,p0=[faint.max(),c,1.4,0],
                               bounds=([0,c-4,.6,-np.inf],[np.inf,c+4,4,np.inf]))
            assert abs(pars[1]-c) < 3.99 and .601 < pars[2] < 3.99
            z = vacuum(pars[1])/vacuum(REST[i])-1
        line = abs(wav-REST[i]*(1+Z)) < (5 if i==0 else 3.5)
        yield [j,i,nominal,worst,z,faint[line].sum(),bright[line].sum()]


def main():
    table = np.loadtxt(HERE/'measurements.csv',delimiter=',',skiprows=1)
    assert table.shape == (20,390) and np.isfinite(table).all()
    assert np.array_equal(table[:,:2],np.indices((4,5)).reshape(2,-1).T)
    result = np.array(list(measure(table)))
    print('Q1 separation (arcsec)',np.linalg.norm(np.diff(positions(),axis=0)))
    print('block, line, nominal ratio, worst ratio, redshift, faint and bright amplitudes')
    for j,i,r,s,z,a,b in result:
        print(int(j),LINES[int(i)],round(r,4),round(s,4),round(z,7),round(a,2),round(b,2))
    z = result[:,4].reshape(4,5)[:,1:]
    means = z.mean(axis=1)
    print('Block means, mean and sample SD',means,means.mean(),means.std(ddof=1))
    print('Extrema',result[:,2:4].min(axis=0),result[:,2:4].max(axis=0))
    print('All lines',z.min(),z.max())


if __name__ == '__main__':
    main()
