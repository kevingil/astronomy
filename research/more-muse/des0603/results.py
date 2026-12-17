"""Cross-match every discovery and remeasured peak with space catalogs."""
from gather import *
from astropy.coordinates import SkyCoord
import matplotlib.pyplot as plt
from scipy.ndimage import gaussian_filter,map_coordinates
from scipy.stats import median_abs_deviation as mad
cat=read('catalog.csv')
sky=SkyCoord([float(r['ra']) for r in cat],[float(r['dec']) for r in cat],unit='deg')
def match(r):
    c=SkyCoord(float(r['ra']),float(r['dec']),unit='deg')
    d=c.separation(sky).arcsec
    k=d.argmin()
    return dict(nearest=d[k],product=cat[k]['product'],label=cat[k]['label'])
def main():
    pairs=[]
    for label,filename in [('optical','tests'),('blue','blue-results'),('uv','uv-results'),('carbon','carbon-results')]:
        for r in read(filename+'.csv'):
            pairs.append(dict(search=label,id=r['id'],sign=r['sign'],z=r['z'],ra=r['ra'],dec=r['dec'],repeat=r['repeat'],**match(r)))
    if pairs:save('cross.csv',pairs)
    if Path('centers.csv').exists():
        save('fitted.csv',[dict(**r,**match(r)) for r in read('centers.csv')])
    fig,ax=plt.subplots(1,2,figsize=(12,6),layout='constrained')
    y,x=np.mgrid[-18.75:18.75:.042,-18.75:18.75:.042]
    ra=gs.a-x/(3600*np.cos(np.deg2rad(gs.b)))
    dec=gs.b+y/3600
    for panel,band in zip(ax,['f200lp','f140w']):
        f=np.load(next(dest.glob('*'+band+'*.npz')))
        w=WCS(fits.Header.fromstring(f['h'].item())).celestial
        u,v=w.all_world2pix(ra,dec,0)
        m=map_coordinates(gaussian_filter(f['m'],1),[v-float(f['y']),u-float(f['x'])],order=1)
        panel.imshow(np.arcsinh((m-np.nanmedian(m))/mad(m.ravel(),scale='normal',nan_policy='omit')),origin='lower',cmap='gray',vmin=-1.6,vmax=6,extent=(-18.75,18.75,-18.75,18.75))
        panel.add_patch(plt.Circle((0,0),3,fill=False,color='#21aeba',lw=.85))
        for r in pairs:
            if r['sign']!=r['repeat'] or r['sign']!='1':continue
            dx=(gs.a-float(r['ra']))*3600*np.cos(np.deg2rad(gs.b))
            dy=(float(r['dec'])-gs.b)*3600
            panel.add_patch(plt.Circle((dx,dy),.52,fill=False,color={'optical':'#ffb633','uv':'#3eebd2','blue':'#4391ff','carbon':'#f0479a'}[r['search']],lw=1.25))
        panel.set_title('HST '+band.upper())
        panel.set_xlabel('West (arcsec)')
    ax[0].set_ylabel('North (arcsec)')
    fig.savefig('footprint.png',dpi=111)
if __name__=='__main__':main()
