from gather import *
from inventory import fits,WCS,io,np
from image import get
from astropy.table import Table
def fetch(t):
    name=t['productFilename']
    url='https://mast.stsci.edu/api/v0.1/Download/file?uri='+t['dataURI']
    rec=dict(name=name,url=url,hdr='',start='',size='',sha='',error='')
    try:
        if name.endswith('.ecsv'):
            r=requests.get(url,timeout=50)
            r.raise_for_status()
            data=r.content
            rec.update(start=0,size=len(data),sha=hashlib.sha256(data).hexdigest())
            (dest/name).write_bytes(data)
            tab=Table.read(dest/name,format='ascii.ecsv')
            print(name,len(tab),tab.colnames[:9],flush=True)
        else:
            hdr=get(url,0,172800)
            stream=io.BytesIO(hdr)
            p=fits.Header.fromfile(stream)
            h=fits.Header.fromfile(stream)
            assert h['BITPIX']==-32 and h['EXTNAME']=='SCI'
            w=WCS(h).celestial
            x,y=np.rint(w.all_world2pix(gs.a,gs.b,0)).astype(int)
            width=h['NAXIS1']
            radius=round(19/(np.sqrt(abs(np.linalg.det(w.pixel_scale_matrix)))*3600))
            assert min(x,y,width-x,h['NAXIS2']-y)>radius
            start=stream.tell()+4*(y-radius)*width
            n=2*radius*width*4
            raw=get(url,start,n)
            m=np.frombuffer(raw,dtype='>f4').reshape(2*radius,width)[:,x-radius:x+radius]
            rec.update(hdr=hashlib.sha256(hdr).hexdigest(),start=start,size=n,sha=hashlib.sha256(raw).hexdigest())
            np.savez(dest/(name+'.npz'),x=x-radius,y=y-radius,h=h.tostring(),m=m)
            print(name,p.get('TARGNAME'),p.get('TITLE'),np.nanpercentile(m,[2,50,99]),flush=True)
    except Exception as e:
        rec['error']=repr(e)[:200]
        print(name,rec['error'],flush=True)
    return rec
if __name__=='__main__':
    jobs={t['productFilename']:t for t in read('products.csv') if t['productFilename'].endswith('.ecsv') or ('total' not in t['productFilename'] and t['productFilename'].endswith(('_jcvga4_drc.fits','_icvg04_drz.fits')))}
    with ThreadPoolExecutor(3) as pool:
        save('hubble.csv',list(pool.map(fetch,jobs.values())))
