from download import *
from astropy.table import Table
from astropy.coordinates import SkyCoord
from scipy.ndimage import map_coordinates
def fetch_cam(t):
    name=t['obs_id']
    base='https://mast.stsci.edu/api/v0.1/Download/file?uri=mast:JWST/product/'+name
    r=next(row for row in read('mast-queries.csv') if row['idx']==t['idx'])
    a,b=float(r['ra']),float(r['dec'])
    row=dict(idx=t['idx'],name=name,url=base+'_i2d.fits',start='',size='',hdr_sha='',sha='',cat_sha='',error='')
    cat=[]
    try:
        hdr=get(row['url'],0,172800)
        stream=io.BytesIO(hdr)
        fits.Header.fromfile(stream)
        h=fits.Header.fromfile(stream)
        offset=stream.tell()
        w=WCS(h).celestial
        assert h['BITPIX']==-32 and h['EXTNAME']=='SCI'
        x,y=np.round(w.all_world2pix(a,b,0)).astype(int)
        width=h['NAXIS1']
        radius=int(4/(np.sqrt(abs(np.linalg.det(w.pixel_scale_matrix)))*3600))+4
        assert min(x,y,h['NAXIS2']-y,width-x)>radius
        start=offset+4*(y-radius)*width
        n=2*radius*width*4
        raw=get(row['url'],start,n)
        m=np.frombuffer(raw,dtype='>f4').reshape(2*radius,width)[:,x-radius:x+radius]
        np.savez(cache/(name+'.npz'),x=x-radius,y=y-radius,h=h.tostring(),m=m)
        row.update(start=start,size=n,hdr_sha=hashlib.sha256(hdr).hexdigest(),sha=hashlib.sha256(raw).hexdigest())
        print(name,n,np.isfinite(m).mean(),flush=True)
        q=requests.get(base+'_cat.ecsv',timeout=120)
        q.raise_for_status()
        row['cat_sha']=hashlib.sha256(q.content).hexdigest()
        (cache/(name+'.ecsv')).write_bytes(q.content)
        tab=Table.read(io.BytesIO(q.content),format='ascii.ecsv')
        c=tab['sky_centroid']
        sep=c.separation(SkyCoord(a,b,unit='deg')).arcsec
        cat=[dict(idx=t['idx'],product=name,label=tab['label'][k],ra=c.ra.deg[k],dec=c.dec.deg[k],sep=sep[k]) for k in np.where(sep<4)[0]]
    except Exception as e:
        row['error']=repr(e)[:220]
        print(name,row['error'],flush=True)
    return row,cat
if __name__=='__main__':
    jobs=[t for t in read('mast.csv') if t['idx']=='4' or (t['idx']=='0' and t['proposal_id']=='1180' and t['filters'] in ['F115W','F200W','F356W'])]
    with ThreadPoolExecutor(3) as pool:out=list(pool.map(fetch_cam,jobs))
    save('images.csv',[r for r,_ in out])
    rows=[r for _,rs in out for r in rs]
    if rows:save('catalog.csv',rows)
