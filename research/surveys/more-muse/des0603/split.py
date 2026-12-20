"""Read individual HST exposures, preserving their own distortions and flag masks."""
from field2 import *
def get(r):
    name=r['productFilename']
    url='https://mast.stsci.edu/api/v0.1/Download/file?uri='+r['dataURI']
    response=requests.get(url,timeout=160)
    response.raise_for_status()
    assert len(response.content)==int(r['size'])
    with fits.open(io.BytesIO(response.content)) as hd:
        p=hd[0].header
        y,x=np.mgrid[-7:7.01:.025,-7:7.01:.025]
        ra=a-x/3600/c
        dec=b+y/3600
        for hdu in hd:
            h=hdu.header
            if h.get('EXTNAME')!='SCI':continue
            w=WCS(h,hd).celestial
            cx,cy=w.all_world2pix(a,b,0)
            if not (0<cx<h['NAXIS1'] and 0<cy<h['NAXIS2']):continue
            chip=h['EXTVER']
            u,v=w.all_world2pix(ra,dec,0)
            dq=hd['DQ',chip].data
            im=hdu.data
            err=hd['ERR',chip].data
            kw=dict(m=map_coordinates(im,[v,u],order=1,cval=np.nan),dq=map_coordinates(dq,[v,u],order=0,cval=1),err=map_coordinates(err,[v,u],order=1,cval=np.nan))
            np.savez_compressed(dest/(name+'.npz'),**kw)
            row=dict(name=name,url=url,sha=hashlib.sha256(response.content).hexdigest(),date=p['DATE-OBS'],time=p['TIME-OBS'],filter=p['FILTER'],exptime=p['EXPTIME'],units=h['BUNIT'],cx=cx,cy=cy,chip=chip,photflam=h.get('PHOTFLAM',p.get('PHOTFLAM')),photplam=h.get('PHOTPLAM',p.get('PHOTPLAM')))
            print(name,chip,cx,cy,np.nanmedian(kw['m']),flush=True)
            return row
        raise RuntimeError(name)
if __name__=='__main__':
    tab=json.loads((dest/'opt2-hstproducts').read_bytes())['data']
    jobs=[r for r in tab if r['productFilename'].startswith('hst_16773') and r['productFilename'].endswith(('_flc.fits','_flt.fits'))]
    assert len(jobs)==5
    with ThreadPoolExecutor(2) as p:save('independent.csv',list(p.map(get,jobs)))
