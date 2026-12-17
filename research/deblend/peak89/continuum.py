"""Local MUSE continuum and compact emission, with a flexible neighbor model."""
from catalogue import *
from morph import fit_stamp
from scipy.optimize import least_squares
from scipy.stats import median_abs_deviation as mad
from track import fit,lines,samples
from scipy.ndimage import gaussian_filter1d
wave=np.arange(4800,9300,1.25)
peaks=[89,22,41,58,78,85,277,293,2,4,114]
def locations():
    rows=read('../NE-positions.csv')
    m,w=fits.getdata(cache/'VIS.fits',header=True)
    result=[]
    for k in peaks:
        q=rows[k]
        j,i=int(q['px']),int(q['py'])
        dx,dy=fit_stamp(m,i,j)[0][:2]
        result.append([float(q['x'])+dx*.1,float(q['y'])+dy*.1])
    return np.array(result)
def extract(j):
    ra,dec,dir,_,off=field('NE')
    pos=locations()
    out=[]
    meta=[]
    for k in bands:
        f=np.load(dir/f'{j}-{k}.npz')
        flux=f['flux']
        assert hashlib.sha256(flux.tobytes()).hexdigest()==read(dir/f'{j}-{k}.csv')[0]['science']
        w=WCS(fits.Header.fromstring(f['h'].item()))
        px,py=np.array(w.all_world2pix(ra,dec,0))-[float(off[j][c]) for c in ['dx','dy']]
        yy,xx=np.indices(flux.shape[1:])
        x,y=(xx-px)*.2,(yy-py)*.2
        region=np.hypot(x-pos[0,0]-.3,y-pos[0,1]+.55)<3.3
        spec=flux[:,region].astype(float)
        x,y=x[region],y[region]
        vx=x-pos[:,0,None]
        vy=y-pos[:,1,None]
        l=f['wave']
        use=(abs(l-k-112.5)<108)&(abs(l-5333)>12)&(abs(l-6955)>10)&(abs(l-7164)>10)
        white=np.nanmedian(spec[use],axis=0)
        def psf(d2,s):
            # Moffat beta=2.8, s is FWHM
            r2=s*s/(4*(2**(1/2.8)-1))
            return .04*1.8/(np.pi*r2)*(1+d2/r2)**(-2.8)
        def design(p,mode=0):
            dx,dy,width=p
            u,v=vx-dx,vy-dy
            d2=u*u+v*v
            core=psf(d2,width)
            arr=[*core,x**0,x,y]
            for h in [1,2]:
                halo=psf(d2[h],1.9*width)
                arr.extend([halo,u[h]*core[h],v[h]*core[h],u[h]*v[h]*core[h],(u[h]**2-v[h]**2)*core[h]])
                if mode==1:arr.extend([u[h]*halo,v[h]*halo])
            if mode==2:
                # Smooth along a straight filament. Allow transverse displacement.
                X,Y=x-pos[0,0],y-pos[0,1]
                t=X*.966-Y*.259
                z=Y*.966+X*.259
                plume=np.exp(-.5*(t/.82)**2)
                arr.extend([plume,plume*t,plume*z,plume*t*z])
            return np.array(arr)
        def residual(p):
            A=design(p)
            return white-np.linalg.lstsq(A.T,white,rcond=None)[0]@A
        opt=least_squares(residual,[0,0,.85],bounds=([-.20,-.20,.59],[.2,.2,1.24]))
        dx,dy,width=opt.x
        data=[]
        for mode in range(3):
            A=design(opt.x,mode)
            weights=np.linalg.pinv(A.T)[:4]
            for weight in weights:
                data.append(np.interp(np.arange(k,k+225,1.25),l,spec@weight))
            meta.append(dict(j=j,k=k,mode=mode,dx=dx,dy=dy,fwhm=width,scatter=mad(opt.fun,scale='normal'),noise=np.linalg.norm(weights[0]),peak=weights[0]@white,galaxy=weights[1]@white))
        out.append(np.array(data))
    print(j,flush=True)
    return np.hstack(out).reshape(3,4,-1),meta
def report(d):
    rows=[]
    summary=[]
    for stage,s in [('first',d[:2]),('later',d[2:]),('both',d)]:
        for mode,cube in enumerate(s.mean(axis=0)):
            for idx,f in zip(peaks,cube):
                for name in ['O2','Hb','O3']:
                    spec=np.interp(samples+lines[name]*1.431,wave,f)
                    v,w,r,area,amp,rms,level=fit(spec,name)
                    rows.append(dict(id=idx,stage=stage,mode=mode,line=name,v=v,width=w,area=area,ratio=r,amp=amp,rms=rms,level=level))
                for group in np.array_split(np.arange(len(wave)),18):
                    y=f[group]*wave[group]**2/2.998e6
                    summary.append(dict(id=idx,stage=stage,mode=mode,lam=wave[group].mean(),nJy=np.median(y),scatter=mad(y,scale='normal')))
    save('compact.csv',rows)
    save('sed.csv',summary)
if __name__=='__main__':
    with ThreadPoolExecutor(2) as pool:allargs=list(pool.map(extract,range(4)))
    save('alignment.csv',[r for _,part in allargs for r in part])
    d=np.array([z for z,_ in allargs])
    np.savez_compressed(cache/'local89.npz',d=d)
    report(d)
