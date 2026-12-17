"""Direct and line maps of the four associations flagged by the joint search."""
from project import *
from scipy.ndimage import map_coordinates
import matplotlib.pyplot as plt
import warnings
warnings.filterwarnings('ignore','All-NaN')
groups=[('NE',0,-9,.26225,6562.8,'Hα'),('NE',0,-5,.4093,5006.84,'[O III]'),('NE',1,14,.431,5006.84,'[O III]'),('SW',8.6,0,.9219,3727.42,'[O II]')]
def sample(job):
    key,cx,cy,z,line,label=job
    a,b,dir,prefix,off=field(key)
    dy,dx=np.mgrid[-6:6:241j,-6:6:241j]
    x=dx+cx
    y=dy+cy
    m,h=fits.getdata(dir/(prefix+'VIS.fits'),header=True)
    u,v=WCS(h).all_world2pix(a-x/(3600*np.cos(np.deg2rad(b))),b+y/3600,0)
    image=map_coordinates(m,[v,u],order=1)
    axes=[]
    lam=line*(1+z)
    k=min(bands,key=lambda q:abs(q+112.5-lam))
    for j in range(4):
        path=dir/f'{j}-{k}.npz'
        f=np.load(path)
        d=f['flux']
        assert hashlib.sha256(d.tobytes()).hexdigest()==read(path.with_suffix('.csv'))[0]['science']
        w=WCS(fits.Header.fromstring(f['h'].item()))
        u0,v0=np.array(w.all_world2pix(a,b,0))-[float(off[j][c]) for c in ['dx','dy']]
        dif=f['wave']-lam
        side=(abs(dif)>14)&(abs(dif)<24)
        use=abs(dif)<(8 if line==3727.42 else 6)
        continuum=np.nanmedian(d[side],axis=0)
        lineimage=(np.nanmean(d[use],axis=0)-continuum)*use.sum()
        axes.append(map_coordinates(lineimage,[v0+y/.2,u0+x/.2],order=1))
    trials=read(key+'-results.csv')
    t=centers(key)
    known=[r for r in t if min(float(r['sep']),float(r['d11']))<=.65]
    idx=sorted(set(int(r['id']) for r in trials if r['sign']==r['repeat']=='1' and float(r['dist'])>.65 and abs(z-float(r['z']))<.002))
    return image,np.mean(axes[:2],axis=0),np.mean(axes[2:],axis=0),known,[t[i] for i in idx]
def draw():
    fig,axs=plt.subplots(4,3,figsize=(11,14),layout='constrained')
    rows=[]
    with ThreadPoolExecutor(2) as pool:res=list(pool.map(sample,groups))
    for axrow,job,result in zip(axs,groups,res):
        key,cx,cy,z,line,label=job
        vis,first,later,known,peaks=result
        for ax,m,title in zip(axrow,[vis,first,later],['Euclid VIS',label+' · first',label+' · later']):
            s=mad(m.ravel(),nan_policy='omit',scale='normal')
            a=np.arcsinh((m-np.nanmedian(m))/s)
            ax.imshow(a,origin='lower',extent=(cx-6,cx+6,cy-6,cy+6),vmin=-1,vmax=np.nanpercentile(a,99.85),cmap='magma')
            for t in peaks+known:
                x,y=float(t['x']),float(t['y'])
                if max(abs(x-cx),abs(y-cy))>5.9:continue
                if t in peaks:
                    ax.add_patch(plt.Circle((x,y),.24,color='cyan',fill=False,lw=.8))
                    if ax==axrow[0]:
                        ax.text(x+.15,y+.2,t['id'],color='white',fontsize=7)
                        rows.append(dict(key=key,id=t['id'],z=z,x=x,y=y,ra=t['ra'],dec=t['dec'],near=min(float(t['d11']),float(t['sep']))))
                else:ax.plot(x,y,'+',c='lime',ms=5,mew=.75)
            ax.set_title(f'{key}   {z:.4f}   {title}',fontsize=10)
            if ax==axrow[0]:ax.set_ylabel('North (″)')
            if ax in axs[-1]:ax.set_xlabel('West (″)')
    save('features.csv',rows)
    fig.savefig('features.png',dpi=105)
if __name__=='__main__':draw()
