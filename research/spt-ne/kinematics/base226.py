import sys
sys.path.insert(0,'..')
from grid import load,cache,bands,center
from retrieve import np,read,save,hashlib,WCS,fits,ThreadPoolExecutor
from scipy.ndimage import map_coordinates,gaussian_filter,maximum_filter
from scipy.optimize import least_squares
from scipy.stats import median_abs_deviation as mad
from pathlib import Path
def project(a,b):
    return np.array([(ra-a)*3600*np.cos(np.deg2rad(dec)),(b-dec)*3600])
def coord(x,y):
    return ra-x/(3600*np.cos(np.deg2rad(dec))),dec+y/3600
ra,dec=62.8143603,-48.31736245
ref=project(*center)
def near(f,r=2.5):
    a=[]
    for t in read(f):
        x,y=project(*[float(t[k]) for k in ('ra','dec')])
        if np.hypot(x,y)<r:a.append((float(np.hypot(x,y)),float(x),float(y),t))
    return sorted(a,key=lambda i:i[0])
if __name__=='__main__':
    for f in ['../../deblend/NE-positions.csv','../../deblend/segments/NE-positions.csv','../../deblend/segments/NE-mer.csv','../isolated/results.csv']:
        print(f)
        for r,x,y,t in near(f,2)[:6]:print('%.3f %.2f %.2f'%(r,x,y),{k:t[k] for k in 'id tag strength scale contrast object_id sep lam'.split() if k in t})
