from native import *
from astropy.coordinates import SkyCoord
from scipy.ndimage import map_coordinates
import matplotlib.pyplot as plt
def stack(rows):
    y,x=np.mgrid[-2.8:2.81:.05,-2.8:2.81:.05]
    values=[]
    for r in rows:
        src=np.load(dest/f"corner-{r['trial']}-{r['j']}-{r['line']}.npz")
        d,v,u,w=[src[k] for k in ('d','v','x','y')]
        assert hashlib.sha256(d.tobytes()).hexdigest()==r['sha']
        off=abs(v-float(r['lam']))
        mask=off<3.5
        sky=np.nanmean(d[(off>10)&(off<25)],axis=0)
        m=np.nansum(d[mask]-sky,axis=0)
        values.append(map_coordinates(m,[(y-w[0,0])/.2,(x-u[0,0])/.2],order=1))
    return x,y,np.nanmean(values,axis=0)
def fit(x,y,d):
    ok=np.hypot(x,y)<2
    x,y,v=x[ok],y[ok],d[ok]
    j=np.argmax(v)
    def residual(p):
        a,b,s,t,h,c=p
        return h*np.exp(-.5*(((x-a)/s)**2+((y-b)/t)**2))+c-v
    p=least_squares(residual,[x[j],y[j],.4,.4,max(v),0],bounds=([-2,-2,.17,.17,0,-np.inf],[2,2,1.3,1.3,np.inf,np.inf]))
    return p.x,int(any(p.active_mask))
if __name__=='__main__':
    meta=read('native.csv')
    cat=read('catalog.csv')
    coord=SkyCoord([float(t['ra']) for t in cat],[float(t['dec']) for t in cat],unit='deg')
    rows=[]
    fig,axes=plt.subplots(3,4,figsize=(10,8.1),layout='constrained')
    for i,axis in zip([2,0,1],axes):
        q=read('trials.csv')[i]
        ra,dec=float(q['ra']),float(q['dec'])
        for ax,(name,group) in zip(axis,[(name,g) for name in ['OIII','Ha' if i==1 else 'OII'] for g in [early,late]]):
            x,y,m=stack([t for t in meta if int(t['trial'])==i and int(t['j']) in group and t['line']==name])
            (a,b,s,t,h,c),bound=fit(x,y,m)
            loc=SkyCoord(ra-a/3600/np.cos(np.deg2rad(dec)),dec+b/3600,unit='deg')
            sep=loc.separation(coord).arcsec
            j=sep.argmin()
            stage='early' if group==early else 'late'
            rows.append(dict(trial=i,stage=stage,line=name,west=a,north=b,sigma_x=s,sigma_y=t,height=h,boundary=bound,ra=loc.ra.deg,dec=loc.dec.deg,nearest=sep[j],product=cat[j]['product'],label=cat[j]['label']))
            ax.imshow(m,origin='lower',extent=(-2.8,2.8,-2.8,2.8),cmap='magma',vmin=np.percentile(m,7),vmax=np.percentile(m,99.9))
            ax.plot(0,0,'+',color='white')
            ax.add_patch(plt.Circle((a,b),.27,fill=False,color='cyan'))
            line_name={"OIII":"[O III]","OII":"[O II]","Ha":"Hα"}[name]
            ax.set_title(f"#{i}   {line_name}   {stage}")
            ax.axis('off')
    save('peaks.csv',rows)
    fig.savefig('corners.png',dpi=110)
