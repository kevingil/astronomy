"""Determine whether line velocity changes across the elongated host of trials 1 and 2."""
from screen import *
from fit import fit
from scipy.ndimage import map_coordinates
import matplotlib.pyplot as plt
def run():
    ra,dec=np.mean([[float(r[k]) for k in ('ra','dec')] for r in read('trials.csv')[1:3]],axis=0)
    offsets=read('early-offsets.csv')+read('late-offsets.csv')
    z=.6294
    lam=5006.84*(1+z)
    rows=[]
    coord=np.arange(-1.6,1.61,.2)
    fig,axes=plt.subplots(1,2,figsize=(9,3.7),sharey=True)
    for ax,group in zip(axes,[early,late]):
        spectra=[]
        for j in group:
            v,d,w0=load(j,7800)
            pos=np.array(w0.all_world2pix(ra,dec,0))-[float(offsets[j][k]) for k in ('dx','dy')]
            yy,xx=np.indices(d.shape[1:])
            x,y=(xx-pos[0])*.2,(yy-pos[1])*.2
            use=np.abs(v-lam)<30
            r=np.hypot(x,y)
            sky=np.nanmedian(d[use][:,(r>2)&(r<3)],axis=1)
            spec=[]
            for u in coord:
                mask=np.hypot(x-.949*u,y+.316*u)<.35
                f=np.nanmean(d[use][:,mask],axis=1)-sky
                spec.append(f-np.nanmedian(f))
            spectra.append(spec)
        matrix=np.mean(spectra,axis=0)
        vel=299792.458*(v[use]/lam-1)
        step=np.mean(np.diff(vel))
        ax.imshow(matrix.T,origin='lower',extent=(-1.7,1.7,vel.min()-step/2,vel.max()+step/2),aspect='auto',cmap='magma',vmin=-.4,vmax=np.percentile(matrix,99))
        ax.set_ylim(-490,490)
        for u,spec in zip(coord,matrix):
            pick=np.abs(vel)<275
            center=v[use][pick][np.argmax(spec[pick])]
            mu,width,flux,snr=fit(v[use],spec,center)
            speed=(mu/lam-1)*299792.458
            rows.append(dict(group=group[0],offset=round(u,1),velocity=round(speed,1),width=round(width,2),peak=round(snr,2)))
            if snr>3:ax.plot(u,speed,'o',mfc='none',mec='cyan',ms=5)
        ax.set_title('Discovery' if group==early else 'Later observations')
    fig.supxlabel('Offset along galaxy toward the west (arcsec)')
    fig.supylabel('Velocity relative to z = 0.6294 (km/s)')
    fig.tight_layout()
    fig.savefig('gradient.png',dpi=120)
    save('gradient.csv',rows)
if __name__=='__main__':run()
