from pathlib import Path
import csv
import numpy as np
from scipy.spatial import cKDTree
from scipy.ndimage import maximum_filter
from scipy.stats import binom
from astropy.io import fits
from astropy.wcs import WCS

def project(center):
    sky = WCS(naxis=2)
    sky.wcs.crpix = [0, 0]
    sky.wcs.crval = center
    sky.wcs.ctype = ["RA---TAN", "DEC--TAN"]
    sky.wcs.cdelt = [1/3600, 1/3600]
    return sky

import sys
base = Path(__file__).resolve().parent
for trial in csv.DictReader(open(base/'pilot.csv')):
    target = [float(trial[k]) for k in ('ra','dec')]
    pos = [int(trial[k]) for k in ('x','y')]
    center = target
    for i in range(6):
        center = center + (target - project(center).all_pix2world([pos],1)[0])
    sky = project(center)
    images = []
    for rec in csv.DictReader(open(base/'events.csv')):
        if rec['name'].startswith('BOSS') != (trial['field']=='field0'):
            continue
        path = Path(sys.argv[1]) / rec['filename']
        if not path.exists():
            path = path.parent / rec['obs']
        with fits.open(path) as f:
            h = f['EVENTS'].header
            d = f['EVENTS'].data
            d = d[(d['energy']>=500)&(d['energy']<=7000)&np.isin(d['grade'],[0,2,3,4,6])]
            w = project([h['TCRVL11'], h['TCRVL12']])
            w.wcs.crpix = [h['TCRPX11'], h['TCRPX12']]
            w.wcs.cdelt = [h['TCDLT11'], h['TCDLT12']]
            images.append(sky.all_world2pix(w.all_pix2world(np.c_[d['x'],d['y']],1),1))
    half = len(images)//2
    d,v = [cKDTree(np.vstack(group)) for group in (images[:half], images[half:])]
    y,x = np.mgrid[-300:301,-300:301]
    counts = d.query_ball_point(np.c_[x.ravel(),y.ravel()],2,return_length=True).reshape(x.shape)
    mask = (x*x+y*y<=90000)&(counts>=10)&(maximum_filter(counts,size=5)==counts)
    points = []
    for j,i in sorted(zip(*np.where(mask)),key=lambda a:-int(counts[a])):
        p = np.array([x[j,i],y[j,i]])
        if all(np.linalg.norm(p-q)>5 for q in points):
            points.append(p)
    print(trial['field'],center,len(points),points[int(trial['id'])-1])
    assert list(points[int(trial['id'])-1]) == pos
    on = v.query_ball_point(points,2,return_length=True)
    off = v.query_ball_point(points,15,return_length=True)-v.query_ball_point(points,6,return_length=True)
    visits = sum(cKDTree(a).query_ball_point(points,2,return_length=True)>0 for a in images[half:])
    passed = (on>=8)&(visits>=2)&(len(points)*binom.sf(on-1,on+off,8/197)<.001)
    assert passed[int(trial['id'])-1]
    print("passing peaks",passed.sum(), "selected later",on[int(trial["id"])-1],off[int(trial["id"])-1])
