from disk import *
from scipy.ndimage import gaussian_filter1d
from scipy.stats import median_abs_deviation as mad
import matplotlib.pyplot as plt
def project(j,k):
    f=np.load(dest/f'context-{j}-{k}.npz')
    x,y,v,d=[f[n] for n in ['x','y','v','d']]
    assert hashlib.sha256(d.tobytes()).hexdigest()==next(t for t in read('context.csv') if int(t['j'])==j and int(t['k'])==k)['science']
    x=x+1.95 if k==6665 else x-13
    y=y-2.08 if k==6665 else y+4.5
    return x,y,v,d
def plot():
    fig,axes=plt.subplots(2,3,figsize=(12,8),layout='constrained')
    rows=[]
    for j,row in zip([1,6],axes):
        for ax,k,line,z,label in zip(row,[6665,6665,7935],[6562.8,6583.45,6562.8],[.0251503,.0251503,.2166],['Hα','[N II]','Hα at z ≈ 0.217']):
            x,y,v,d=project(j,k)
            dd=gaussian_filter(d.astype(float),(.8,.8,.8))-gaussian_filter(d.astype(float),(3,.8,.8))
            vel=(v/line/(1+z)-1)*299792.458
            ok=abs(vel)<360
            a=dd[ok]
            peak=np.max(a,axis=0)
            s=mad(dd[ok].ravel(),nan_policy='omit',scale='normal')
            k0=a.argmax(axis=0)
            m=vel[ok][k0]
            m[peak<4*s]=np.nan
            img=ax.pcolormesh(x,y,m,cmap='RdBu_r',vmin=-275,vmax=275)
            ax.set_title(label+' · block '+str(j))
            if k==6665:
                ax.add_patch(plt.Circle((0,0),1.1,facecolor='0.5',edgecolor='none'))
                for name,a,b in [('N',.55,1.6),('S',.25,-2.55),('NW',1.35,2.10)]:
                    ax.add_patch(plt.Circle((a,b),.42,color='k',fill=False,lw=1))
                    for r1,r2 in [(0,.5),(.5,1.15)]:
                        r=np.hypot(x-a,y-b)
                        vals=m[(r>=r1)&(r<r2)&(np.hypot(x,y)>1.1)&np.isfinite(m)]
                        rows.append(dict(j=j,line=label,region=name,r=r1,n=len(vals),v=np.median(vals)))
                ax.set(xlim=(-10,10),ylim=(-10,10))
            else:
                ax.set(xlim=(-5,5),ylim=(-5,5))
                ax.add_patch(plt.Circle((1.4,-.7),.42,color='k',fill=False,lw=1))
            ax.set_aspect('equal')
            ax.set_xlabel('West (″)')
            if ax==row[0]:ax.set_ylabel('North (″)')
    fig.colorbar(img,ax=axes,label='Peak velocity relative to reference (km/s)',shrink=.8)
    fig.savefig('disk.png',dpi=99)
    save('velocity.csv',rows)
if __name__=='__main__':plot()
