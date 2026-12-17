"""Search positive and negative redshift patterns on the discovery grid."""
from grid import base, cache, bands, np, sys, x, y, center, read
from retrieve import save
from astropy.wcs import WCS
from scipy.spatial import cKDTree
from scipy.ndimage import maximum_filter
import warnings
warnings.filterwarnings('ignore', 'All-NaN slice encountered')

# Air wavelengths. The two [O II] components count as one transition group.
lines = np.array([3727.42,4861.33,4958.91,5006.84,6562.80,6583.45])
names = ['OII','Hb','weak','OIII','Ha','NII']
def reference():
    w = WCS(naxis=2)
    w.wcs.crpix = [71.,71.]
    w.wcs.crval = center
    w.wcs.cdelt = [-.4/3600,.4/3600]
    w.wcs.ctype = ['RA---TAN','DEC--TAN']
    return w

def stack(first, chunks=bands):
    cube = np.full((3600,*x.shape),np.nan,'f')
    for b in chunks:
        a,c = [np.load(cache/f'grid-{j}-{b}.npy') for j in [first,first+1]]
        d = (a+c)/np.sqrt(np.float32(2))
        s = 1.4826*np.nanmedian(abs(d[:,::2,::2]),axis=(1,2))
        idx=int((b-4800)/1.25)
        cube[idx:idx+180] = d / np.maximum(s,1)[:,None,None]
    # Never boost a noisy spatial location because a few channels look quiet.
    local = np.nanmedian(abs(cube[::4]),axis=0)*1.4826
    cube /= np.maximum(local,1)
    return np.nan_to_num(cube,copy=False)

def indices(z):
    return np.rint((lines*(1+np.asarray(z)[...,None])-4800)/1.25).astype(int)

def scores(cube,z):
    ix=indices(z)
    a=cube[ix.clip(0,len(cube)-1)]
    a[(ix<0)|(ix>=len(cube))]=0
    return a

def scan(cube):
    # Retain pointwise maximum over a narrow redshift neighborhood per sky pixel.
    # Preserve separate spatial peaks. Identical cuts for both signs.
    out=[]
    for k in range(100,4301,20):
        z=np.arange(k-1,k+21)*.0002
        a=scores(cube,z)
        for sign in [1,-1]:
            b=np.sort(sign*a,axis=1)
            top,mid,third=b[:,-1],b[:,-2],b[:,-3]
            stat=np.minimum(top,9)+np.minimum(mid,9)+np.minimum(third,9)
            mask=(top>=4.5)&(mid>=3.2)&(third>=2.2)&(stat>=13)
            if not mask.any():
                continue
            stat[~mask]=0
            idx=np.argwhere(mask & (maximum_filter(stat,(3,5,5))==stat))
            for l,i,j in idx:
                if l==0 or l==len(z)-1:
                    continue
                out.append((float(stat[l,i,j]),sign,int(i),int(j),round(float(z[l]),5),a[l,:,i,j].copy()))
    return out

def catalog():
    cat=[r for r in read(base/'../ab/catalog/catalog.csv') if r['field']=='NE']
    return cat,cKDTree(np.array(reference().all_world2pix([[float(r['ra']),float(r['dec'])] for r in cat],0)))

def tabulate(peaks):
    cat,tree=catalog()
    rows=[]
    for stat,sign,i,j,z,v in sorted(peaks,key=lambda p:(p[0],sum(abs(p[-1]))),reverse=True):
        if any(r['sign']==sign and abs(z-r['z'])<.0015 and np.hypot(i-r['i'],j-r['j'])<3.1 for r in rows):
            continue
        ra,dec=reference().all_pix2world(j,i,0)
        dist,n=tree.query([j,i])
        rows.append(dict(id=len(rows),sign=sign,i=i,j=j,ra=round(float(ra),8),dec=round(float(dec),8),
                         radius=round(float(np.hypot(x[i,j],y[i,j])*.2),2),z=z,score=round(stat,2),
                         sep=round(.4*dist,3),survey=cat[n]['survey'],neighbor=cat[n]['id'],
                         **dict(zip(names,np.round(v,2)))))
    return rows

if __name__=='__main__':
    d=stack(0)
    peaks=scan(d)
    rows=tabulate(peaks)
    save(base/'discoveries.csv',rows)
    print(len(peaks),len(rows),sum(r['sign']<0 for r in rows))
