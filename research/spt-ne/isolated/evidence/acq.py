from masks import *
from astropy.utils.exceptions import AstropyWarning
import warnings
warnings.simplefilter('ignore',AstropyWarning)
def acq(t):
    url='https://archive.gemini.edu/file/'+t['name']
    r=requests.get(url,timeout=90);r.raise_for_status()
    data=bz2.decompress(r.content) if r.content.startswith(b'BZh') else r.content
    assert t['data_md5']==hashlib.md5(data).hexdigest()
    out=[]
    with fits.open(io.BytesIO(data)) as hd:
        m=hd[0].header
        for i,h in enumerate(hd[1:],1):
            if h.data is None or not isinstance(h,fits.ImageHDU):continue
            w=WCS(h.header).celestial
            x,y=w.all_world2pix(ra,dec,0)
            s=h.data.shape
            out.append(dict(name=t['name'],url=url,md5=t['data_md5'],mask=m['MASKNAME'],pa=m['PA'],po=m['POFFSET'],qo=m['QOFFSET'],i=i,detsec=h.header['DETSEC'],nx=s[1],ny=s[0],x=float(x),y=float(y),dx=w.pixel_scale_matrix[0,0]*3600,dy=w.pixel_scale_matrix[1,1]*3600,ang=w.pixel_scale_matrix[1,0]*3600))
            if 0<x<s[1] and 0<y<s[0]:
                xi,yi=int(x),int(y)
                patch=h.data[yi-180:yi+181,max(0,xi-180):xi+181]
                print(t['name'],out[-1],np.percentile(patch,[0,5,30,50,80,95,99,100]),flush=True)
                np.savez_compressed(t['name']+'.npz',patch=patch,x=float(x)-max(0,xi-180),y=float(y)-yi+180)
    return out
def run():
    t=[t for t in read('../../perimeter/priority/img-gemini.csv') if t['name'] in ['S20131107S0101.fits','S20130828S0138.fits']]
    rows=[]
    for a in t:
        rows.extend(acq(a));save('acquisitions.csv',rows)
if __name__=='__main__':run()
