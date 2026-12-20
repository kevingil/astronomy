"""Test the fixed line, quantify its asymmetry and inspect predicted companions."""
from single import *
from fit import fit,extract,image,centroid
from scipy.ndimage import map_coordinates
import matplotlib.pyplot as plt
from scipy.optimize import least_squares
mu=7421.25
def data(j):
    p=dest/f'native-{j}.npz'
    with np.load(p) as h:
        v,d,x,y=[h[k] for k in ('v','d','x','y')]
    assert hashlib.sha256(d.tobytes()).hexdigest()==read('native.csv')[j]['sha']
    return v,d,x,y
def side(f,v,lam):
    x=v-lam
    if min(abs(x))>1:return np.nan
    fs=[]
    for n in range(-35,36):
        w=np.exp(-.5*((x-1.25*n)/1.5)**2)
        fs.append(np.nansum(f*w)/np.sum(w))
    near=fs[:27]+fs[44:]
    return (fs[35]-np.nanmedian(near))/mad(near,scale='normal',nan_policy='omit')
def models(f,v):
    ok=abs(v-mu)<16
    x=v[ok]-mu
    y=f[ok]
    def model(p):
        b,s,h,c,left,right=p
        return b+s*x+h*np.exp(-.5*((x-c)/np.where(x<c,left,right))**2)
    def oii(p):
        b,s,h,c,width,r=p
        return b+s*x+h*(np.exp(-.5*((x-c)/width)**2)+r*np.exp(-.5*((x-c-2.79*(mu+c)/3726.03)/width)**2))
    info={}
    for func,low,high in [(model,[.85,.85],[6,6]),(oii,[.85,.3],[5,1.6])]:
        p=least_squares(lambda p:func(p)-y,[0,0,max(y),-1,1.3,1],bounds=([-np.inf,-np.inf,0,-7,*low],[np.inf,np.inf,np.inf,3,*high]))
        info[func.__name__]=(p.x,p.cost,func(p.x))
    return x+mu,info
if __name__=='__main__':
    rows=[];fits_out=[];extra=[]
    yp,xp=np.mgrid[-2.5:2.51:.05,-2.5:2.51:.05]
    fig,axes=plt.subplots(2,2,figsize=(9,6),width_ratios=[1,1.8])
    for ax,group,phase in zip(axes,[early,late],['early','late']):
        spec=[];maps=[];neighbors=[];scores=[]
        for j in group:
            v,d,x,y=data(j)
            im=image(v,d,mu)
            f=extract(v,d,x,y,0,0)
            spec.append(f)
            neighbors.append(extract(v,d,x,y,.62,.93))
            dx,dy,s,h,b=centroid(im,x,y)
            lam,width,flux,snr=fit(v,f,mu)
            score=np.load(dest/f'filtered-{j}-7050.npy')[297,54,55]
            scores.append(score)
            rows.append(dict(j=j,phase=phase,fixed=score,air=lam,sigma=width,flux=flux,peak=snr,west=dx,north=dy,spatial_sigma=s))
            maps.append(map_coordinates(im,[(yp-y.min())/.2,(xp-x.min())/.2],order=1))
        f=np.nanmean(spec,axis=0)
        u,m=models(f,v)
        a,c,line=m['model']
        b,k,pair=m['oii']
        fits_out.append(dict(phase=phase,score=sum(scores)/np.sqrt(len(scores)),peak=mu+a[3],blue=a[4],red=a[5],cost=c,oii_peak=mu+b[3],oii_ratio=b[5],oii_width=b[4],oii_cost=k))
        for key,z,ls in [('OII',(mu+b[3])/3726.03-1,[3868.76,3889.05,4101.74,4340.47]),('OIII',lam/5006.84-1,[3727.42,4861.33,4958.91]),('Ha',lam/6562.8-1,[4861.33,4958.91,5006.84,6583.45,6716.44,6730.82]),('Lya',(mu+a[3]+2.04)/1215.67-1,[1238.82,1242.8,1334.53,1393.76,1402.77,1486.5])]:
            for l in ls:
                q=l*(1+z)-(2.15 if key=='Lya' else 0)
                extra.append(dict(phase=phase,interpretation=key,z=z,rest=l,air=q,score=side(f,v,q)))
        ax[0].imshow(np.nanmean(maps,axis=0),extent=(-2.5,2.5,-2.5,2.5),origin='lower',cmap='inferno')
        ax[0].add_patch(plt.Circle((0,0),.62,color='cyan',fill=False))
        ax[0].plot(.62,.93,'+',color='lime')
        ax[0].set_ylabel(phase.capitalize()+'   ·   North (arcsec)')
        ax[1].step(v,f,where='mid',lw=1.35,label='Line aperture')
        ax[1].step(v,np.nanmean(neighbors,axis=0),where='mid',lw=1,label='Webb neighbor')
        ax[1].plot(u,line,label='Asymmetric fit')
        ax[1].plot(u,pair,ls='--',label='[O II] fit')
        ax[1].set(xlim=(7405,7438),ylim=(-65,max(f[abs(v-mu)<10])*1.17))
    axes[0,1].legend(fontsize=7)
    axes[1,0].set_xlabel('West (arcsec)')
    axes[1,1].set_xlabel('Observed air wavelength (Å)')
    fig.tight_layout()
    fig.savefig('line.png',dpi=115)
    save('fixed.csv',rows)
    save('models.csv',fits_out)
    save('predictions.csv',extra)
