"""Inspect the four positive NE offsets in direct imaging and raw science arrays."""
import sys
sys.path.insert(0,'..')
from grid import *
from retrieve import fits,save
from fit import extract
from scipy.ndimage import map_coordinates,gaussian_filter
import matplotlib.pyplot as plt
from scipy.stats import median_abs_deviation as mad
def native(t,k):
    lam=4800+1.25*int(t[k])
    b=min(bands,key=lambda a:abs(a+112.5-lam))
    out=[]
    for j in range(4):
        v,a,xy=load(j,b)
        cx,cy=xy+[2*(int(t['j'])-70),2*(int(t['i'])-70)]
        y,x=np.indices(a.shape[1:])
        z=extract(v,a,(x-cx)*.2,(y-cy)*.2,0,0)
        mask=(abs(v-lam)>7)&(abs(v-lam)<22)
        out.append((v-lam,(z-np.nanmedian(z[mask]))/mad(z[mask],scale='normal',nan_policy='omit')))
    return out
if __name__=='__main__':
    q=[t for t in read('uv.csv') if t['sign']=='1' and float(t['sep'])>.5]
    fig,axes=plt.subplots(len(q),4,figsize=(11,8),layout='constrained')
    m,h=fits.getdata(cache/'VIS.fits',header=True)
    w=WCS(h).celestial
    for t,row in zip(q,axes):
        u,v=w.all_world2pix(float(t['ra']),float(t['dec']),0)
        y,x=np.mgrid[-22:22:.35,-22:22:.35]
        z=map_coordinates(gaussian_filter(m,.8),[v+y,u+x],order=1)
        row[0].imshow(np.arcsinh((z-np.median(z))/mad(z.ravel(),scale='normal')),cmap='gray',origin='lower',vmin=-1.5,vmax=4)
        row[0].add_patch(plt.Circle((62.85,62.85),17.7,fill=False,color='orange'))
        row[0].axis('off')
        row[0].set_title('VIS   #'+t['id'])
        for ax,k in zip(row[1:],'kpr'):
            out=native(t,k)
            for j,(v,z) in enumerate(out):
                ax.plot(v,z,color='#1a6e84' if j<2 else '#b64b19',alpha=.78,lw=1)
            ax.set_xlim(-15,15)
            ax.set_ylim(-6, max(6,max(np.nanmax(z[abs(v)<14]) for v,z in out)*1.1))
            ax.axvline(0,lw=.7,ls='--',color='black')
            ax.set_title(f"{4800+int(t[k])*1.25:g} Å")
            ax.spines[['top','right']].set_visible(False)
    fig.savefig('offsets.png',dpi=110)
