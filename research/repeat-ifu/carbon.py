from download import *
from scipy.stats import median_abs_deviation as mad
import matplotlib.pyplot as plt
from collections import defaultdict
import warnings
warnings.filterwarnings('ignore',module='astropy.wcs')
freq=1900.5369/(1+6.52111)
def extract(t):
    path=cache/(t['name']+'.fits')
    assert hashlib.sha256(path.read_bytes()).hexdigest()==t['sha']
    with fits.open(path) as f:
        h=f[0].header
        w=WCS(h).celestial
        a=f[0].data.squeeze()
        assert h['BUNIT'].lower()=='jy/beam'
        nu=(h['CRVAL3']+(np.arange(len(a))+1-h['CRPIX3'])*h['CDELT3'])/1e9
        vel=(1-nu/freq)*299792.458
        off=(abs(vel)>300)&(abs(vel)<=650)
        on=abs(vel)<=150
        assert off.sum()>10
        return w,vel[on],a[on]-np.nanmean(a[off],axis=0)
def measure(group,ax):
    maps=[]
    for t in group:
        w,vel,data=extract(t)
        if maps:assert np.max(np.abs(w.wcs.crpix-w0.wcs.crpix))<.1 and np.allclose(w.wcs.crval,w0.wcs.crval,atol=1e-7,rtol=0)
        maps.append((vel,data))
        w0=w
    # Partition overlapping windows at their midpoint and report a single project score.
    maps.sort(key=lambda t:t[0].mean())
    if len(maps)==2:
        mid=.5*(max(maps[0][0])+min(maps[1][0]))
        v,m=zip(*[(v[sel],m[sel]) for (v,m),sel in zip(maps,[maps[0][0]<mid,maps[1][0]>=mid])])
        vel=np.concatenate(v)
        data=np.concatenate(m)
    else:vel,data=maps[0]
    im=np.nanmean(data,axis=0)*1e3
    scale=float(group[0]['scale'])
    qx,qy=w.all_world2pix(36.110621,-47.19149,0)
    x,y=np.rint(w.all_world2pix(36.10993,-47.19147,0)).astype(int)
    yy,xx=np.indices(im.shape)
    r=np.hypot(xx-qx,yy-qy)*scale
    sky=(r>1.14)&(r<2.4)
    bg=np.nanmedian(im[sky])
    rms=mad(im[sky],scale='normal',nan_policy='omit')
    z=(im-bg)/rms
    sy,sx=np.unravel_index(np.argmax(np.where(r<.32,z,-np.inf)),z.shape)
    ox,oy=np.rint(w.all_world2pix(36.10993,-47.19147,0)-np.array([qx,qy])+[sx,sy]).astype(int)
    proj=next(t['proposal_id'] for t in read('alma.csv') if t['member_ous_uid'].replace('/','_').endswith(group[0]['name'].split('-')[0]))
    ax.pcolormesh((xx-qx)*scale,(yy-qy)*scale,z,cmap='RdBu_r',vmin=-5,vmax=5,shading='auto')
    ax.set(aspect='equal',xlim=(-1.2,2.6),ylim=(-1.9,1.9),title=proj)
    ax.add_patch(plt.Circle((1.69,.072),.23,color='orange',fill=False,lw=1.6))
    return dict(proposal=proj,windows=len(group),freq=freq,lo=vel.min(),hi=vel.max(),channels=len(vel),bmaj=group[0]['bmaj'],bmin=group[0]['bmin'],
             mJy_beam=im[y,x],scatter=rms,score=z[y,x],central_peak=z[sy,sx],offset_x=(sx-qx)*scale,offset_y=(sy-qy)*scale,aligned=z[oy,ox])
if __name__=='__main__':
    groups=defaultdict(list)
    for t in read('alma-cubes.csv'):
        if not t['error']:groups[t['name'].split('-')[0]].append(t)
    fig,axes=plt.subplots(1,len(groups),figsize=(4*len(groups),4),squeeze=False)
    rows=[measure(g,ax) for g,ax in zip(groups.values(),axes[0])]
    save('carbon.csv',rows)
    fig.supxlabel('West of quasar (arcsec)')
    fig.supylabel('North of quasar (arcsec)')
    fig.tight_layout()
    fig.savefig('carbon.png',dpi=115)
