"""Post-hoc, independent field registration to Legacy Survey DR11. Exclude central 5 arcsec."""
from lines import *
from scipy.ndimage import map_coordinates,gaussian_filter
from scipy.signal import correlate

def robust(im,scale):
    valid=np.isfinite(im)
    im=np.nan_to_num(im-np.nanmedian(im))
    im=gaussian_filter(im,scale)-gaussian_filter(im,10)
    mad=1.4826*np.nanmedian(abs(im[valid]-np.nanmedian(im[valid])))
    return np.clip(im/mad,-3,12)

def solve(i,oid):
    k=keys[i];a,b=positions[k]
    p=TEMP/('ref'+oid)
    with fits.open(p) as h:
        f=h[1].data
        v=np.isfinite(f).mean(axis=0)>.8
        img=np.nanmedian(f,axis=0)
        w=WCS(h[1].header).celestial
        x,y=w.world_to_pixel_values(a,b)
    with fits.open(TEMP/f'wide{i}') as h:
        ref=np.nanmean(h[0].data[1:],axis=0)
        wt=WCS(h[0].header).celestial
    j,u=np.indices(img.shape)
    xx,yy=wt.world_to_pixel_values(*w.pixel_to_world_values(u,j))
    star=map_coordinates(robust(ref,1.1),[yy,xx],order=1)
    data=robust(img,1.6)
    use=(np.hypot(u-x,j-y)>25)&(gaussian_filter(v.astype(float),3)>.99)&(xx>18)&(xx<ref.shape[1]-19)&(yy>18)&(yy<ref.shape[0]-19)
    def fit(mask):
        t=(data-data[mask].mean())*mask
        def cc(a,b):
            m,n=a.shape
            return correlate(a,b,mode='full',method='fft')[m-16:m+15,n-16:n+15]
        score=cc(t,star)/np.sqrt((t*t).sum()*cc(mask.astype(float),star**2))
        r,c=np.unravel_index(np.argmax(score),score.shape)
        def sub(z,j):
            if j in (0,len(z)-1):return float(j)
            return j+.5*(z[j-1]-z[j+1])/(z[j-1]+z[j+1]-2*z[j])
        dx,dy=sub(score[r],c)-15,sub(score[:,c],r)-15
        east,north=w.pixel_scale_matrix@np.array([dx,dy])*3600
        return np.array([east,north,score[r,c]])
    off=fit(use)
    half=np.median(u[use])
    left,right=fit(use&(u<=half)),fit(use&(u>half))
    error=np.linalg.norm(left[:2]-right[:2])
    return dict(name=k,obs=oid,east=round(off[0],3),north=round(off[1],3),score=round(off[2],3),
                split_error=round(error,3),accept=error<.4 and min(left[2],right[2])>.15 and off[2]>.25,
                sha256=hashlib.sha256(p.read_bytes()).hexdigest())

if __name__=='__main__':
    out=[]
    for i in [1,2,6,5,9]:
        for r in read(TEMP/f'eso{i}'):
            oid=r['obs_id']
            if not (TEMP/('ref'+oid)).exists():continue
            z=solve(i,oid)
            print(*list(z.values())[:-1],flush=True)
            out.append(z)
    write('alignment',out)
