import sys
sys.path.insert(0,'..')
from inputs import *
import numpy as np
from scipy.ndimage import gaussian_filter,uniform_filter1d,median_filter
from scipy.stats import median_abs_deviation as mad
records=sorted([r for r in read('REBELS-25-inputs.csv') if r['module']=='A'],key=lambda t:t['name'])
products={r['productFilename']:r for r in read('REBELS-25-products.csv')}
folder=cache/'rebels-masked'
folder.mkdir(exist_ok=True)
def store(name,rows):
    with open(name,'w') as f:
        writer=csv.DictWriter(f,rows[0],lineterminator='\n')
        writer.writeheader()
        writer.writerows(rows)
def table(name):
    with open(name) as h:return list(csv.DictReader(h))
def select(group):return [r for r in records if r['name'].split('_')[1] in group]
def wcs(r):
    data=(cache/(r['name']+'-0-86400')).read_bytes()
    assert hashlib.sha256(data).hexdigest()==r['sha']
    f=io.BytesIO(data)
    fits.Header.fromfile(f)
    return WCS(fits.Header.fromfile(f))
def kernel(a):
    good=np.isfinite(a)&(a!=0)&(a>-.25)
    a[~good]=np.nan
    a-=np.nanmedian(a,axis=0)
    weights=gaussian_filter(good.astype('f'),(1.05,1.15))
    q=gaussian_filter(np.nan_to_num(a),(1.05,1.15))/np.maximum(weights,.2)
    bg=uniform_filter1d(q,23,axis=1)
    d=q-.5*(np.roll(bg,16,axis=1)+np.roll(bg,-16,axis=1))
    d-=np.median(d,axis=0)
    # Robust scale in 32-pixel blocks. Limit any one dither's contribution.
    rms=1.4826*np.median(abs(d).reshape(64,32,64,32),axis=(1,3))
    from scipy.ndimage import zoom
    sig=zoom(rms,32,order=1)
    s=np.clip(d/np.maximum(sig,np.median(sig)*.35),-15,15)
    s[weights<.82]=0
    s[:10]=s[-10:]=0
    s[:,:32]=s[:,-32:]=0
    return s
def one(r):
    p=folder/(r['name']+'.npy')
    if p.with_suffix('.csv').exists():return table(p.with_suffix('.csv'))[0]
    data,meta=part(products[r['name']],int(r['offset']),2048*2048*4,keep=False)
    a=np.frombuffer(data,dtype='>f4').reshape(2048,2048).astype('f')
    d=kernel(a) if r['grism']=='GRISMR' else kernel(a.T.copy()).T.copy()
    d=d.astype('f2')
    np.save(p,d)
    meta.update(filtered=hashlib.sha256(d.tobytes()).hexdigest())
    store(p.with_suffix('.csv'),[meta])
    print(r['name'],flush=True)
    return meta
groups={'early':['03101','11101'],'late':['06101','14101'],'independent':['02101','04101']}
if __name__=='__main__':
    for k,g in groups.items():
        with ThreadPoolExecutor(2) as pool:store(k+'.csv',list(pool.map(one,select(g))))
