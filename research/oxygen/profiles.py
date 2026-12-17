from doublet import *
from scipy.optimize import least_squares
from scipy.stats import median_abs_deviation as mad
import matplotlib.pyplot as plt
from astropy.io import fits
import warnings
warnings.filterwarnings('ignore','All-NaN slice encountered')

def extract_all(key):
    w,*_=field(key)
    offsets=read('../ab/muse/'+('ne' if key=='spt-ne' else 'core')+'-offsets.csv')
    trials=[r for r in read('results.csv') if r['field']==key and r['sign']==r['repeat']=='1' and min(float(r[k]) for k in ['sep','dr11'])>.6]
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
    rows=[]
    for key in ('spt-ne','spt-core'):
        trials,blocks=extract_all(key)
        fig,axes=plt.subplots((len(trials)+2)//3,3,figsize=(12,2.3*((len(trials)+2)//3)),squeeze=False)
        for t,f,ax in zip(trials,blocks.transpose(1,0,2),axes.ravel()):
            z=float(t['z'])
            for phase,sl in [('early',f[:2]),('late',f[2:]),('all',f)]:
                g=np.nanmean(sl,axis=0)
                p,delta,x,u,model=profile(g,z)
                r=z+p[0]/rest[0]
                rows.append(dict(field=key,id=t['id'],phase=phase,z=round(r,7),width=round(p[1],3),peak=round(p[2],2),
                    ratio=round(p[3],2),sep=round(p[4],3),expected=round(2.79*(1+r),3),improvement=round(delta,2),support=fmt(support(g,r))))
                ax.plot(x,u if phase!='all' else model,lw=1.1,color={'early':'teal','late':'darkorange','all':'black'}[phase])
            ax.set_xlim(-12,17)
            m=(abs(x-2.5)<14)&np.isfinite(u)
            ax.set_ylim(min(-3,min(u[m])-1),max(5,1.35*max(u[m])))
            ax.set_title(f"#{t['id']}   {4800+int(t['k'])*1.25:.1f} Å",fontsize=10)
        for ax in axes.ravel()[len(trials):]:ax.axis('off')
        fig.supxlabel('Offset from blue component (Å)')
        fig.supylabel('Local scatter units')
        fig.tight_layout()
        fig.savefig(key+'.png',dpi=115)
    save('profiles.csv',rows)
