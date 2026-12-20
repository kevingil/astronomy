"""Wider line maps of optical trial 2 and published member 2667."""
from gather import *
from astropy.coordinates import SkyCoord
from scipy.ndimage import gaussian_filter,map_coordinates
import matplotlib.pyplot as plt
from scipy.stats import median_abs_deviation as mad
import warnings
warnings.filterwarnings('ignore',module='astropy.wcs')
a,b=90.98990,-35.97093
c=np.cos(np.deg2rad(b))
c2667=SkyCoord('06h03m57.81s -35d58m14.85s')
x2=(a-c2667.ra.deg)*3600*c
y2=(c2667.dec.deg-b)*3600
shifts=read('early-offsets.csv')+read('late-offsets.csv')
def one(job):
    j,k=job
    u,v=[float(shifts[j][r]) for r in ('dx','dy')]
    t=cubes.blocks[j]
    url=make('https://dataportal.eso.org/dataPortal/soda/sync',ID=t['access_url'].split('ID=')[-1],CIRCLE=f'{a+u*.2/3600/c} {b-v*.2/3600} 0.00225',BAND=f'{(k-45)*1e-10:.7e} {(k+45)*1e-10:.7e}')
    r=requests.get(url,timeout=85)
    r.raise_for_status()
    with fits.open(io.BytesIO(r.content)) as hd:
        h=hd[0].header
        assert ' '.join(h[key] for key in h if key.startswith('PROV'))==t['raw']
        d=hd['DATA'].data
        w=WCS(hd['DATA'].header)
        l=w.spectral.pixel_to_world_values(np.arange(len(d)))*1e10
        x,y=w.celestial.all_world2pix(a,b,0)
        np.savez_compressed(dest/f'line-{j}-{k}.npz',cube=d,x=x-u,y=y-v,l=l)
        return dict(j=j,k=k,url=url,block=t['obs_id'],sha=hashlib.sha256(d.tobytes()).hexdigest())
def fetch():
    with ThreadPoolExecutor(3) as p:save('maps.csv',list(p.map(one,[(j,k) for j in range(4) for k in [7488,7417,7270,5575]])))
if __name__=='__main__' and 'fetch' in sys.argv:fetch()
def draw():
    y,x=np.mgrid[-4.5:4.501:.025,-6:6.001:.025]
    ra=a-x/3600/c
    dec=b+y/3600
    fig,axes=plt.subplots(3,2,figsize=(11,12),layout='constrained')
    for band,ax in zip(['f200lp','f140w'],axes[0]):
        f=np.load(next(dest.glob('*'+band+'*.npz')))
        w=WCS(fits.Header.fromstring(f['h'].item())).celestial
        u,v=w.all_world2pix(ra,dec,0)
        m=map_coordinates(gaussian_filter(f['m'],1),[v-float(f['y']),u-float(f['x'])],order=1)
        ax.imshow(np.arcsinh((m-np.nanmedian(m))/mad(m.ravel(),scale='normal')),origin='lower',cmap='gray',vmin=-1.6,vmax=4,extent=(-6,6,-4.5,4.5))
        ax.set_title('HST '+band.upper())
    rows=[]
    for k,ax in zip([7488,7417,7270,5575],axes[1:].flat):
        images=[]
        for j in range(4):
            f=np.load(dest/f'line-{j}-{k}.npz')
            d,l=f['cube'],f['l']
            t=next(r for r in read('maps.csv') if int(r['j'])==j and int(r['k'])==k)
            assert hashlib.sha256(d.tobytes()).hexdigest()==t['sha']
            z=np.abs(l-k)
            q=np.nanmedian(d[(z>13)&(z<34)],axis=0)
            img=np.nanmean(d[z<(5 if k==5575 else 3.6)],axis=0)-q
            m=map_coordinates(gaussian_filter(np.nan_to_num(img),.95),[y/.2+f['y'],x/.2+f['x']],order=1)
            s=(m-np.nanmedian(m))/mad(m.ravel(),scale='normal')
            images.append(s)
            for label,xx,yy in [('peak',0,0),('2667',x2,y2)]:
                iy,ix=np.indices(q.shape)
                r=np.hypot(ix-f['x']-xx/.2,iy-f['y']-yy/.2)
                a1=np.nanmean(d[:,r<2.5],axis=1)-np.nanmedian(d[:,(r>6)&(r<10)],axis=1)
                rows.extend(dict(j=j,k=k,location=label,wave=u,flux=h) for u,h in zip(l,a1))
        p=sum(images)/2
        ax.imshow(np.arcsinh(p),origin='lower',extent=(-6,6,-4.5,4.5),cmap='magma',vmin=-1.4,vmax=4.4)
        ax.set_title('MUSE around '+str(k)+' Å')
    for ax in axes.flat:
        for xx,yy,color,label in [(0,0,'#30e1ed','O2'),(x2,y2,'#f7af49','2667')]:
            ax.add_patch(plt.Circle((xx,yy),.48,fill=False,ec=color,lw=1.25))
            ax.text(xx-.5,yy+.7,label,c=color)
    axes[-1,0].set_xlabel('West (arcsec)')
    axes[-1,0].set_ylabel('North (arcsec)')
    fig.savefig('member.png',dpi=106)
    save('apertures.csv',rows)
if __name__=='__main__' and 'draw' in sys.argv:draw()
