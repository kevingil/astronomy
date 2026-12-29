from shape import *
from concurrent.futures import ThreadPoolExecutor
def models(row):
    f=folder/row['name']
    if 'f090w' in f.name:return []
    d=Table.read(f,format='ascii.ecsv')
    c=d['sky_centroid']
    mag=d['aper_total_abmag']
    q=d['CI_70_30']
    name=f.name.replace('_cat.ecsv','_i2d.fits')
    hdr=cache/(name+'-0-172800')
    with hdr.open('rb') as stream:
        fits.Header.fromfile(stream)
        h=fits.Header.fromfile(stream)
        offset=stream.tell()
    w=WCS(h).celestial
    width=h['NAXIS1']
    radius=24
    x,y=w.all_world2pix(c.ra.deg,c.dec.deg,0)
    good=(mag>17)&(mag<23)&(~d['is_extended'])&(q>1.9)&(q<2.8)&(x>26)&(x<width-26)&(y>26)&(y<h['NAXIS2']-26)
    sep=c.separation(SkyCoord(150.136493,1.731686,unit='deg')).arcsec
    ix=np.where(good)[0]
    jobs=[]
    for j in ix[np.argsort(mag[ix]+.007*sep[ix]+abs(q[ix]-2.33))[:6]]:
        jobs.append((name,x[j],y[j],offset,width,w,d['label'][j],q[j],mag[j],sep[j]))
    return jobs
def fit_reference(job):
    name,x,y,offset,width,w,label,ci,mag,sep=job
    x0,y0=round(x),round(y)
    raw,meta=part(dict(productFilename=name,dataURI='mast:JWST/product/'+name),offset+(y0-24)*width*4,48*width*4)
    a=np.frombuffer(raw,dtype='>f4').reshape(48,width)[:,x0-24:x0+24]
    scale=3600*np.sqrt(abs(np.linalg.det(w.pixel_scale_matrix)))
    j,i=np.indices(a.shape)
    u,v=(i-24+x0-x)*scale,(j-24+y0-y)*scale
    r=np.hypot(u,v)
    bg=np.nanmedian(a[r>.34])
    peak=np.nanmax(a[r<.13])-bg
    mask=(r<.26)&np.isfinite(a)
    def resid(p):
        a0,b,sx,sy,rho,h,c=p
        f,g=(u-a0)/sx,(v-b)/sy
        return (h*np.exp(-.5*(f*f+g*g-2*rho*f*g)/(1-rho*rho))+c-(a-bg)/peak)[mask]
    res=least_squares(resid,[0,0,.045,.045,0,1,0],bounds=([-.09,-.09,.008,.008,-.9,.1,-1],[.09,.09,.19,.19,.9,2,1]))
    a0,b,sx,sy,rho,h,c=res.x
    widths=2.355*np.sqrt(np.linalg.eigvalsh([[sx*sx,sx*sy*rho],[sx*sy*rho,sy*sy]]))
    return dict(**meta,label=label,sep=sep,ci=ci,mag=mag,major=widths[1],minor=widths[0],rms=np.sqrt(np.mean(res.fun**2)))
if __name__=='__main__':
    jobs=[j for t in table('cameras.csv')+table('second-cameras.csv') for j in models(t)]
    print(len(jobs),flush=True)
    with ThreadPoolExecutor(3) as p:store('psf.csv',list(p.map(fit_reference,jobs)))
