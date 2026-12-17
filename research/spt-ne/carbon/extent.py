"""Resolve the carbon-system profiles along and across the VIS residual."""
from direct import *
from fit import extract
from controls import solve
from repeat95 import groups
from scipy.ndimage import map_coordinates
def measure():
    q=read('distance.csv')[0]
    pos=read('position.csv')
    reg=read('registration.csv')
    out=[]
    for name,ls in groups:
        lam=air(np.array(ls)*3.6627)
        tile=min(uv.bands,key=lambda t:abs(t+112.5-np.mean(lam)))
        for j in range(4):
            v,d,xy=uv.grid.load(j,tile)
            x0,y0=uv.w.all_world2pix(float(q['ra']),float(q['dec']),0)
            cx,cy=xy+2*(np.array([x0,y0])-70)+np.array([float(pos[j][k]) for k in ['xshift','yshift']])/.2
            y,x=np.mgrid[-23:24,-23:24]
            ix,iy=x+round(cx),y+round(cy)
            u,w=(ix-cx)*.2,(iy-cy)*.2
            sel=abs(v-np.mean(lam))<=18
            f=d[sel][:,iy,ix]
            flux=np.sum(solve(lam,v[sel],f.reshape(len(f),-1)),axis=0).reshape(x.shape)
            sig=np.median([float(t['muse_sig']) for t in reg if int(t['block'])==j and float(t['vis_sig'])<.38 and t['target']=='0'])
            template=np.exp(-.5*(u**2+w**2)/sig**2)
            use=(np.hypot(u,w)<1.4)&np.isfinite(flux)
            A=np.column_stack([x[use] for x in [template,np.ones_like(u),u,w]])
            height,off,s,t=np.linalg.lstsq(A,flux[use],rcond=None)[0]
            model=height*template
            for direction in ['along','across']:
                for n in range(-6,7):
                    dx=n*.4/np.sqrt(2)
                    dy=dx if direction=='along' else -dx
                    mask=(u-dx)**2+(w-dy)**2<.62**2
                    raw,psf=extract(None,np.stack([flux,model]),u,w,dx,dy)
                    out.append(dict(group=name,block=j,direction=direction,step=n,offset=n*.4,seeing=sig,flux=raw,profile=psf,residual=raw-psf))
    save('extent.csv',out)
def plot():
    rows=read('extent.csv')
    fig,axes=plt.subplots(2,3,figsize=(10.6,6),layout='constrained',sharex=True)
    for axrow,mode in zip(axes,['along','across']):
        for ax,(name,l) in zip(axrow,groups):
            d=[r for r in rows if r['group']==name and r['direction']==mode]
            for j,label,color in [(0,'Early','#056788'),(2,'Late','#ad4b16')]:
                v=[r for r in d if int(r['block']) in (j,j+1)]
                raw,psf=np.array([[float(r[k]) for r in v] for k in ['flux','profile']]).reshape(2,2,13).mean(axis=1)
                x=np.arange(-6,7)*.4
                ax.plot(x,raw,'o-',color=color,ms=3,label=label)
                ax.plot(x,psf,'--',color=color,lw=1)
            ax.axhline(0,color='black',lw=.5)
            if mode=='along':ax.set_title(name)
        axrow[0].set_ylabel(mode.capitalize()+'   fitted amplitude')
    axes[0,0].legend(frameon=False)
    fig.supxlabel('Offset on sky (arcsec)')
    fig.savefig('extent.png',dpi=115)
if __name__=='__main__':
    measure()
    plot()
