import sys,hashlib,warnings
from pathlib import Path
sys.path.insert(0,'..')
from grid import load,center,np,cache,bands
from retrieve import save,read,ThreadPoolExecutor
from search import reference
from scipy.ndimage import gaussian_filter1d,uniform_filter1d,maximum_filter,distance_transform_edt,map_coordinates
from scipy.spatial import cKDTree
warnings.filterwarnings('ignore','All-NaN')
axis=np.arange(-82,83)
xx,yy=np.meshgrid(axis,axis)
scale=(1.1,2.5)
def mask():
    good=np.ones(xx.shape,bool)
    for j in range(4):
        wave,d,p=load(j,6600)
        m=distance_transform_edt(np.pad(np.isfinite(d[100]),1))[1:-1,1:-1]
        good&=map_coordinates(m,[yy*2+p[1],xx*2+p[0]],order=1)>=11
    return good
def blur(a,p,s):
    for dim,v in [(2,p[0]),(1,p[1])]:
        i=int(v)+axis*2
        f=np.float32(v%1)
        t=gaussian_filter1d(a,s,axis=dim,truncate=2.8)
        a=(1-f)*t.take(i,axis=dim,mode='clip')+f*t.take(i+1,axis=dim,mode='clip')
    return a
def norm(a):
    q=a[:,::2,::2]
    a-=np.nanmedian(q,axis=(1,2))[:,None,None]
    s=np.nanmedian(abs(q),axis=(1,2))*np.float32(1.4826)
    s[(s>5*np.nanmedian(s))|(s<.12*np.nanmedian(s))]=np.nan
    a/=s[:,None,None]
    noise=np.nanmedian(abs(a[::3]),axis=0)*np.float32(1.4826)
    a/=np.maximum(1,noise)[None,:,:]
    return np.nan_to_num(a,copy=False)
def block(j,b,good):
    wave,d,p=load(j,b)
    t=blur(d,p,1.7)-blur(d,p,3.7)
    t[:,~good]=np.nan
    lam=np.arange(b,b+225,1.25)
    k=int(np.rint((b-wave[0])/1.25))
    assert np.max(abs(wave[k:k+180]-lam))<.16
    bg=uniform_filter1d(np.nan_to_num(t),39,axis=0)
    ret=[]
    for s in scale:
        x=gaussian_filter1d(t,s,axis=0,truncate=3)-bg
        v=norm(x[k:k+180].copy())
        v[(lam>5770)&(lam<6000)]=0
        ret.append(v)
    return ret
def process(b,j,good,trials):
    a,c=[block(k,b,good) for k in (j,j+1)]
    out=[]
    for k in range(2):
        z=norm(np.where(good[None,:,:],a[k]+c[k],np.nan))
        z[(a[k]==0)|(c[k]==0)]=0
        if j==0:
            for sign in [1,-1]:
                u=z*sign
                peak=(u>=6.5)&(a[k]*sign>=1.5)&(c[k]*sign>=1.5)
                if not peak.any():continue
                for l,i,h in np.argwhere(peak&(maximum_filter(u,(5,5,5))==u)):
                    out.append((float(u[l,i,h]),int(sign),int(i),int(h),int(k),b+1.25*l,float(a[k][l,i,h]*sign),float(c[k][l,i,h]*sign)))
        else:
            for t in trials:
                lam=float(t['lam'])
                if int(t['k'])!=k or not b<=lam<b+225:continue
                ix=int(round((lam-b)/1.25)),int(t['i']),int(t['h'])
                f,g,s=(float(x[ix])*int(t['sign']) for x in (a[k],c[k],z))
                out.append(dict(**t,last=round(s,3),b2=round(f,3),b3=round(g,3),repeat=int(s>=5 and min(f,g)>=1.5)))
    print(j,b,len(out),flush=True)
    return out
def freeze():
    return ''.join(hashlib.sha256(Path(n).read_bytes()).hexdigest()+'  '+n+'\n' for n in ('protocol.md','single.py','../grid.py','../retrieve.py','../search.py','../../ab/muse/ne-offsets.csv','../discover.csv','mask.npy','trials.csv'))
def run(j):
    lock=Path('freeze.sha256')
    if j:
        assert freeze()==lock.read_text()
        trials=read('trials.csv')
        good=np.load('mask.npy')
    else:
        assert not lock.exists()
        good=mask()
        print('Sites',good.sum(),flush=True)
        np.save('mask.npy',good)
        trials=[]
    with ThreadPoolExecutor(3) as pool:
        data=[x for group in pool.map(lambda b:process(b,j,good,trials),bands) for x in group]
    if j:
        save('results.csv',sorted(data,key=lambda r:int(r['id'])))
        return
    selected=[]
    for score,sign,i,h,k,lam,f,g in sorted(data,reverse=True):
        if any(sign==r['sign'] and abs(lam-r['lam'])<=7.5 and (i-r['i'])**2+(h-r['h'])**2<=9.765625 for r in selected):continue
        a,b=reference().all_pix2world(h-12,i-12,0)
        selected.append(dict(id=len(selected),sign=sign,i=i,h=h,k=k,lam=lam,ra=round(float(a),8),dec=round(float(b),8),score=round(score,3),b0=round(f,3),b1=round(g,3)))
    print('predictions',len(selected),flush=True)
    save('trials.csv',selected)
    lock.write_text(freeze())
if __name__=='__main__':run(int(sys.argv[1]))
