from core import *
from align import hst
import matplotlib.pyplot as plt
from scipy.ndimage import maximum_filter
from scipy.stats import median_abs_deviation as mad
lines={'Hβ':4861.33,'[O III] 4959':4958.91,'[O III]':5006.84,'[O I]':6300.30,'[N II] 6548':6548.05,'Hα':6562.80,'[N II]':6583.45,'[S II] 6716':6716.44,'[S II] 6731':6730.82}
def stack(ids):
    out={}
    for k,l in bands:
        cubes=[]
        wave=np.arange(k+2,l-2,1.25)
        for j in ids:
            f=np.load(dest/f'central-{j}-{k}.npz')
            v,d=f['v'],f['a']
            i=np.searchsorted(v,wave)
            w=((wave-v[i-1])/(v[i]-v[i-1]))[:,None,None]
            cubes.append(d[i-1]*(1-w)+d[i]*w)
        d=np.nanmean(cubes,axis=0)
        for name,line in lines.items():
            center=line*(1+Z)
            if not k<center<l:continue
            dx=wave-center
            if k==6660 and center<6800:
                use=(wave<6693)|((wave>6767)&(wave<6794))
            elif center>6800:use=((wave>6840)&(wave<6870))|(wave>6915)
            else:use=(abs(dx)>15)&(abs(dx)<32)
            b,a=np.polyfit(dx[use],d[use].reshape(use.sum(),-1),1).reshape(2,*X.shape)
            sub=d-a-b*dx[:,None,None]
            out[name]=dx,sub
    return out
def maps(obs):
    out={}
    for name,(dx,d) in obs.items():
        out[name]=gaussian_filter(np.sum(d[abs(dx)<6.5],axis=0),1)
    return out
radius=np.hypot(X,Y)
def render(ids,label):
    out=stack(ids)
    m=maps(out)
    fig,axs=plt.subplots(2,4,figsize=(13,7),layout='constrained')
    for ax,name in zip(axs.flat,['HST I','Hβ','[O III]','[O I]','Hα','[N II]','[S II] 6716','[S II] 6731']):
        if name=='HST I':z=hst(X+cx,Y+cy,.04)
        else:z=m[name]
        y=z[radius>1.5]
        s=mad(y,scale='normal')
        a=np.arcsinh((z-np.median(y))/s)
        ax.imshow(a,origin='lower',extent=(-2.925,2.925,-2.925,2.925),cmap='magma',vmin=-1.5,vmax=np.percentile(a[radius>.45],99.9))
        ax.set_title(name)
        ax.add_patch(plt.Circle((0,0),.4,color='white',fill=False,lw=.5))
        if ax in axs[-1]:ax.set_xlabel('West (arcsec)')
        if ax in axs[:,0]:ax.set_ylabel('North (arcsec)')
        z=z-gaussian_filter(z,3)
        peaks=np.argwhere((maximum_filter(z,9)==z)&(radius>.4)&(radius<2.75))
        print(name,[(round(X[i,j],2),round(Y[i,j],2),round(z[i,j]/s,2)) for i,j in sorted(peaks,key=lambda p:-z[tuple(p)])[:5]])
    fig.savefig('central-'+label+'.png',dpi=103)
if __name__=='__main__':render([0,2,3],'first')
