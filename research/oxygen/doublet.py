import sys,hashlib
from pathlib import Path
sys.path.insert(0,'../spt-ne')
import search as s
from retrieve import np,read,save,fits
from scipy.ndimage import maximum_filter
from scipy.spatial import cKDTree
from astropy.wcs import WCS
rest=np.array([3726.03,3728.82,3868.76,4101.74,4340.47,4861.33,4958.91,5006.84])
def field(key):
    s.cache=s.base.parents[1]/'xrayhunt_runs'/key
    s.center=(62.814926,-48.315190) if key=='spt-ne' else (62.798511,-48.327225)
    cat=[r for r in read('../ab/catalog/catalog.csv') if r['field']==('NE' if key=='spt-ne' else 'SW')]
    w=s.reference()
    tree=cKDTree(w.all_world2pix([[float(r['ra']),float(r['dec'])] for r in cat],0))
    tractor=fits.getdata(s.cache.parent/'spt-ne/prior-tractorDR11')
    other=cKDTree(np.array(w.all_world2pix(tractor['ra'],tractor['dec'],0)).T)
    return w,tree,other

def extract(c,k,y,x,sign):
    t=((4800+1.25*k)*rest/rest[0]-4800)/1.25
    it=np.floor(t).astype(int)
    return np.array([sign*((1-f)*c[j,y,x]+f*c[j+1,y,x]) if 0<=j<len(c)-1 else np.nan for j,f in zip(it,t-it)])

def peaks(c):
    out=[]
    for k in range(1360,3557,64):
        ix=np.arange(k-1,min(3557,k+64)+1)
        f=((4800+1.25*ix)*rest[1]/rest[0]-4800)/1.25
        j=f.astype(int)
        r=(f-j).astype('f')[:,None,None]
        a,b=c[ix],(1-r)*c[j]+r*c[j+1]
        for sign in [1,-1]:
            score=sign*(a+b)
            keep=(score>=8)&(np.minimum(sign*a,sign*b)>=np.maximum(2.6,.25*score))
            score[~keep]=0
            for l,y,x in np.argwhere(keep & (score==maximum_filter(score,(3,5,5)))):
                if 0<l<len(ix)-1:out.append((score[l,y,x],sign,ix[l],y,x))
    return sorted(out,reverse=True)

def fmt(arr):return ' '.join('%.2f'%n for n in arr)
def early(key):
    w,t1,t2=field(key)
    c=s.stack(0)
    out=[]
    for score,sign,k,y,x in peaks(c):
        if any(abs(k-q['k'])<6 and q['sign']==sign and (y-q['y'])**2+(x-q['x'])**2<=9 for q in out):continue
        ra,dec=w.all_pix2world(x,y,0)
        v=extract(c,k,y,x,sign)
        out.append(dict(field=key,id=len(out),sign=sign,k=k,y=y,x=x,ra=round(float(ra),8),dec=round(float(dec),8),
             sep=round(.4*t1.query([x,y])[0],3),dr11=round(.4*t2.query([x,y])[0],3),
             z=round((4800+1.25*k)/rest[0]-1,7),early=fmt(v)))
    return out
def late(key):
    field(key)
    c=s.stack(2)
    out=[]
    for q in read('trials.csv'):
        if q['field']!=key:continue
        v=extract(c,*[int(q[f]) for f in ('k','y','x','sign')])
        out.append(dict(**q,late=fmt(v),repeat=int(min(v[:2])>=2 and sum(v[:2])>=7)))
    return out
def digest():
    return ''.join(hashlib.sha256(Path(n).read_bytes()).hexdigest()+'  '+n+'\n' for n in ['protocol.md','doublet.py','../spt-ne/search.py','../spt-ne/grid.py','trials.csv'])
if __name__=='__main__':
    save('trials.csv',early('spt-ne')+early('spt-core'))
    with open('freeze.sha256','x') as f:f.write(digest())
    out=late('spt-ne')+late('spt-core')
    save('results.csv',out)
    print(len(out),sum(t['repeat'] for t in out))
