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
    radius=int(3.1/(3600*np.sqrt(abs(np.linalg.det(w.pixel_scale_matrix)))))
    width=h['NAXIS1']
    assert min(x,y,width-x,h['NAXIS2']-y)>radius
    data,rec=part(meta,stream.tell()+(y-radius)*4*width,2*radius*width*4)
    d=np.frombuffer(data,dtype='>f4').reshape(-1,width)[:,x-radius:x+radius]
    rec.update(trial=q["id"],header=hrec['sha'],valid=np.isfinite(d).mean())
    north,west=np.mgrid[-2.45:2.46:.02,-2.45:2.46:.02]
    u,v=w.all_world2pix(ra-west/(3600*np.cos(np.deg2rad(dec))),dec+north/3600,0)
    m=map_coordinates(gaussian_filter(np.nan_to_num(d),.9),[v-y+radius,u-x+radius],order=1)
    return rec,m
if __name__=='__main__':
    jobs=sorted(table('mast.csv'),key=lambda t:t['filters'])
    fig,axes=plt.subplots(3,4,figsize=(12,9))
    coords=table('trials.csv')
    rows=[]
    for line,trial in zip(axes,['3','9','10']):
        q=next(t for t in coords if t['id']==trial)
        with ThreadPoolExecutor(2) as pool:res=list(pool.map(stamp,jobs))
        rows.extend(r for r,m in res)
        for ax,(_,m),t in zip(line,res,jobs):
            a=(m-np.median(m))/mad(m.ravel(),scale='normal')
            ax.imshow(np.arcsinh(a),vmin=-1.4,vmax=4.1,cmap='gray',origin='lower',extent=(-2.45,2.45,-2.45,2.45))
            for c in coords:
                if c['sign']=='-1':continue
                x=(float(q['ra'])-float(c['ra']))*3598
                y=(float(c['dec'])-float(q['dec']))*3600
                if max(abs(x),abs(y))<2.3:
                    color='orange' if c==q else '#26d3dd'
                    ax.add_patch(plt.Circle((x,y),.14,fill=False,color=color))
                    ax.text(x+.14,y+.14,c['id'],color=color)
            if trial=='3':ax.set_title(t['filters'])
    store('stamp.csv',rows)
    fig.supxlabel('West of trial (arcsec)')
    fig.supylabel('North (arcsec)')
    fig.tight_layout()
    fig.savefig('stamp.png',dpi=104)
