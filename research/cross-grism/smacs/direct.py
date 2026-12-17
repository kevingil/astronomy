from geometry import *
from scipy.ndimage import gaussian_filter
import matplotlib.pyplot as plt
def stamp(t):
    name=t['obs_id']+'_i2d.fits'
    meta=dict(productFilename=name,dataURI='mast:JWST/product/'+name)
    hdr,hrec=part(meta,0,172800)
    stream=io.BytesIO(hdr)
    fits.Header.fromfile(stream)
    h=fits.Header.fromfile(stream)
    w=WCS(h).celestial
    assert h['EXTNAME']=='SCI' and h['BITPIX']==-32
    ra,dec=float(q['ra']),float(q['dec'])
    x,y=np.rint(w.all_world2pix(ra,dec,0)).astype(int)
    radius=int(2.4/(3600*np.sqrt(abs(np.linalg.det(w.pixel_scale_matrix)))))
    width=h['NAXIS1']
    assert min(x,y,width-x,h['NAXIS2']-y)>radius
    data,rec=part(meta,stream.tell()+(y-radius)*4*width,2*radius*width*4)
    d=np.frombuffer(data,dtype='>f4').reshape(-1,width)[:,x-radius:x+radius]
    rec.update(header=hrec['sha'],valid=np.isfinite(d).mean())
    north,west=np.mgrid[-1.65:1.66:.02,-1.65:1.66:.02]
    u,v=w.all_world2pix(ra-west/(3600*np.cos(np.deg2rad(dec))),dec+north/3600,0)
    m=map_coordinates(gaussian_filter(np.nan_to_num(d),.9),[v-y+radius,u-x+radius],order=1)
    return rec,m
if __name__=='__main__':
    q=next(t for t in table('trials.csv') if t['id']=='57')
    jobs=sorted(table('mast.csv'),key=lambda t:t['filters'])
    with ThreadPoolExecutor(2) as pool:res=list(pool.map(stamp,jobs))
    store('stamp.csv',[r for r,m in res])
    fig,axes=plt.subplots(1,3,figsize=(9,3.35))
    for ax,(_,m),t in zip(axes,res,jobs):
        a=(m-np.median(m))/mad(m.ravel(),scale='normal')
        ax.imshow(np.arcsinh(a),vmin=-1.4,vmax=3.8,cmap='gray',origin='lower',extent=(-1.65,1.65,-1.65,1.65))
        ax.add_patch(plt.Circle((0,0),.18,fill=False,color='orange'))
        ax.set_title(t['filters'])
    fig.supxlabel('West of trial 57 (arcsec)')
    fig.supylabel('North (arcsec)')
    fig.tight_layout()
    fig.savefig('stamp.png',dpi=110)
