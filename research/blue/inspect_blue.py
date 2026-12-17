from scan import *
from doublet import WCS
rest=waves
from scipy.optimize import least_squares
from scipy.stats import median_abs_deviation as mad
import matplotlib.pyplot as plt
from astropy.io import fits
import warnings
warnings.filterwarnings('ignore','All-NaN slice encountered')

def extract_all(key):
    w,*_=field(key)
    offsets=read('../ab/muse/'+('ne' if key=='spt-ne' else 'core')+'-offsets.csv')
    trials=[r for r in read('results.csv') if r['field']==key and r['sign']==r['repeat']=='1']
    blocks=[]
    for j in range(4):
        chunks=[]
        for k in s.bands:
            path=s.cache/f'{j}-{k}.npz'
            d=np.load(path)
            v=d['wave']
            data=d['flux']
            assert hashlib.sha256(data.tobytes()).hexdigest()==read(path.with_suffix('.csv'))[0]['science']
            w0=WCS(fits.Header.fromstring(d['h'].item()))
            idx=np.rint((np.arange(k,k+225,1.25)-v[0])/1.25).astype(int)
            specs=[]
            for t in trials:
                x,y=np.array(w0.all_world2pix(float(t['ra']),float(t['dec']),0))-[float(offsets[j][n]) for n in ('dx','dy')]
                yy,xx=np.mgrid[-8:9,-8:9]
                yy+=round(y)
                xx+=round(x)
                r=np.hypot(xx-x,yy-y)
                core=r<=3
                ann=(r>5)&(r<=8)
                a=data[idx[:,None],yy[core],xx[core]]
                b=data[idx[:,None],yy[ann],xx[ann]]
                specs.append(np.nanmean(a,axis=1)-np.nanmedian(b,axis=1))
            chunks.append(np.array(specs))
        blocks.append(np.concatenate(chunks,axis=1))
    return trials,np.array(blocks)

v=np.arange(4800,9300,1.25)
def profile(f,z):
    x=v-rest[0]*(1+z)
    band=(abs(x-2.5)<16)&np.isfinite(f)
    off=(abs(x-2.5)>16)&(abs(x-2.5)<65)
    scale=mad(f[off],scale='normal',nan_policy='omit')
    f=(f-np.nanmedian(f[off]))/scale
    def model(p):
        m,w,h,ratio,sep,b,slope=p
        return b+slope*x+h*(np.exp(-.5*((x-m)/w)**2)+ratio*np.exp(-.5*((x-m-sep)/w)**2))
    def fit(low,start,high):
        return least_squares(lambda p:(model(p)-f)[band],start,bounds=(low,high))
    amp=max(1,np.nanmax(f[band]))
    alt=fit([-4,.8,0,0,0,-np.inf,-np.inf],[3,3,amp,0,0,0,0],[10,10,np.inf,1e-9,1e-9,np.inf,np.inf])
    sep=2.79*(1+z)
    pair=fit([-2,.8,0,.28,sep-1.7,-np.inf,-np.inf],[0,1.3,amp,1,sep,0,0],[2,3.7,np.inf,1.65,sep+1.7,np.inf,np.inf])
    return pair.x,2*(alt.cost-pair.cost),x,f,model(pair.x)
def support(f,z):
    out=[]
    for line in rest[2:]:
        x=v-line*(1+z)
        if min(abs(x))>1:out.append(np.nan);continue
        d=np.arange(-45,46)
        m=np.exp(-.5*((x[None,:]-d[:,None]*1.25)/1.6)**2)
        g=m@np.nan_to_num(f)
        off=g[abs(d)>6]
        out.append((g[45]-np.median(off))/mad(off,scale='normal'))
    return out

if __name__=='__main__':
    trials,blocks=extract_all('spt-core')
    fig,axes=plt.subplots(len(trials),4,figsize=(12,9))
    rows=[]
    for t,flux,ax in zip(trials,blocks.transpose(1,0,2),axes):
        z=float(t['z'])
        keys=[0,names.index(t['first']),names.index(t['second'])]
        for k,phase in enumerate(['early','late']):
            f=np.nanmean(flux[k*2:k*2+2],axis=0)
            p,dc,x,fn,m=profile(f,z)
            rows.append(dict(id=t['id'],phase=phase,z=z,shift=p[0],ratio=p[3],width=p[1],separation=p[4],expected=2.79*(1+z),delta=dc,other=fmt(support(f,z))))
            for i,idx in enumerate(keys):
                wave=rest[idx]*(1+z)
                dx=v-wave
                use=(abs(dx)>9)&(abs(dx)<60)
                line=(f-np.nanmedian(f[use]))/mad(f[use],scale='normal',nan_policy='omit')
                ax[i].step(dx,line,where='mid',alpha=.78,lw=1,label=phase)
                ax[i].axvline(0,color='grey',lw=.6)
                if i==0:ax[i].axvline(2.79*(1+z),color='grey',lw=.6)
                ax[i].set(xlim=(-12,15),ylim=(-4,max(6,np.nanmax(line[abs(dx)<14])*1.1,ax[i].get_ylim()[1] if k else 0)))
                ax[i].set_title('[O II]' if i==0 else names[idx])
        ax[0].set_ylabel(f"#{t['id']}   z ≈ {z}")
        from scipy.ndimage import map_coordinates,gaussian_filter
        d,h=fits.getdata(s.cache/'SW-VIS.fits',header=True)
        yy,xx=np.mgrid[-2.5:2.51:.04,-2.5:2.51:.04]
        dec=float(t['dec'])
        u,vv=WCS(h).all_world2pix(float(t['ra'])-xx/(3600*np.cos(np.deg2rad(dec))),dec+yy/3600,0)
        pix=map_coordinates(gaussian_filter(d,.75),[vv,u],order=1)
        ax[3].imshow(np.arcsinh((pix-np.nanpercentile(pix,8))/max(.001,np.nanpercentile(pix,98)/12)),origin='lower',cmap='gray',extent=(-2.5,2.5,-2.5,2.5),vmin=-1,vmax=4)
        ax[3].add_patch(plt.Circle((0,0),.6,fill=False,color='orange'))
        ax[3].set_title('Euclid VIS')
    axes[0,1].legend(fontsize=7)
    fig.supxlabel('Observed wavelength residual (Å)                         Image offset (arcsec)')
    fig.tight_layout()
    fig.savefig('profiles.png',dpi=105)
    save('profiles.csv',rows)
