from geometry import *
from scipy.ndimage import gaussian_filter
import matplotlib.pyplot as plt
def stamp(job):
    q,t=job
    name=t['name'].replace('_cat.ecsv','_i2d.fits')
    meta=dict(productFilename=name,dataURI='mast:JWST/product/'+name)
    hdr,hrec=part(meta,0,172800)
    stream=io.BytesIO(hdr)
    fits.Header.fromfile(stream)
    h=fits.Header.fromfile(stream)
    w=WCS(h).celestial
    assert h['EXTNAME']=='SCI' and h['BITPIX']==-32
    ra,dec=float(q['ra']),float(q['dec'])
    x,y=np.rint(w.all_world2pix(ra,dec,0)).astype(int)
    radius=int(2.05/(3600*np.sqrt(abs(np.linalg.det(w.pixel_scale_matrix)))))
    width=h['NAXIS1']
    if min(x,y,width-x,h['NAXIS2']-y)<=radius:return None
    data,rec=part(meta,stream.tell()+(y-radius)*4*width,2*radius*width*4)
    d=np.frombuffer(data,dtype='>f4').reshape(-1,width)[:,x-radius:x+radius]
    rec.update(trial=q['id'],header=hrec['sha'],valid=np.isfinite(d).mean(),nearest=t['sep'])
    north,west=np.mgrid[-1.35:1.36:.02,-1.35:1.36:.02]
    u,v=w.all_world2pix(ra-west/(3600*np.cos(np.deg2rad(dec))),dec+north/3600,0)
    m=map_coordinates(gaussian_filter(np.nan_to_num(d),.8),[v-y+radius,u-x+radius],order=1)
    return rec,m
if __name__=='__main__':
    jobs=[]
    for q in table('trials.csv'):
        if q['sign']=='-1':continue
        near=sorted((t for t in table('matches.csv') if t['trial']==q['id']),key=lambda t:float(t['sep']))
        if float(near[0]['sep'])<=.15:continue
        jobs.append((q,next(t for t in near if 'f182m' in t['name'] or 'f210m' in t['name'])))
        jobs.append((q,next(t for t in near if q['oxygen'].lower() in t['name'])))
    with ThreadPoolExecutor(2) as p:res=list(p.map(stamp,jobs))
    fig,axes=plt.subplots(3,6,figsize=(13.2,7))
    rows=[]
    for ax,job,result in zip(axes.ravel(),jobs,res):
        ax.axis('off')
        if not result:continue
        rec,d=result
        rows.append(rec)
        q,t=job
        a=(d-np.median(d))/max(mad(d.ravel(),scale='normal'),1.e-8)
        ax.imshow(np.arcsinh(a),vmin=-1.8,vmax=4.2,cmap='gray',origin='lower',extent=(-1.35,1.35,-1.35,1.35))
        ax.add_patch(plt.Circle((0,0),.15,fill=False,color='orange'))
        ax.set_title(f"#{q['id']}  {t['name'].split('_')[-2][-5:].upper()}  {float(t['sep']):.2f}″",fontsize=10)
    fig.tight_layout()
    fig.savefig('images.png',dpi=110)
    store('stamps.csv',rows)
