"""Line kinematics at and around #116 and independent Legacy catalog checks."""
from morph import *
from fit import arrays,extract,fit,rest
def catalog(rows):
    out=[]
    for dr in [10,11]:
        a=fits.getdata(cache/f'prior-tractorDR{dr}')
        for r in rows:
            ra,dec=map(float,(r['ra'],r['dec']))
            if r['id']=='84':
                ra,dec=62.804145,-48.317131
            d=SkyCoord(a['ra'],a['dec'],unit='deg').separation(SkyCoord(ra,dec,unit='deg')).arcsec
            for k in np.argsort(d)[:3]:
                out.append(dict(id=r['id'],release=dr,brick=a['brickname'][k],objid=a['objid'][k],
                    sep=round(d[k],3),ra=a['ra'][k],dec=a['dec'][k],kind=a['type'][k],
                    primary=a['brick_primary'][k],maskbits=a['maskbits'][k],
                    snr_r=round(a['flux_r'][k]*np.sqrt(a['flux_ivar_r'][k]),2),fracflux_r=a['fracflux_r'][k]))
    return out
def structure():
    rows=[]
    for j in range(4):
        v,a,x,y=arrays(116,j)
        for label,dx,dy in [('center',0,0),('optical',.87,-.52),('bridge',1.35,-1.35),('bright',2.5,-2.48)]:
            f=extract(v,a,x,y,dx,dy)
            for name in ['OIII','weak','Hb']:
                l=rest[name]
                mu,s,flux,snr=fit(v,f,l*(1.42445 if label=='bright' else 1.4252))
                rows.append(dict(j=j,location=label,line=name,z=round(mu/l-1,6),width=round(s,2),flux=round(flux,1),peak=round(snr,2)))
    return rows

def nearby_vis():
    out=[]
    m,h=fits.getdata(cache/'VIS.fits',header=True)
    for i,j in [(628,406),(621,415)]:
        for r in [5,6,7,8]:
            p,g,b,sse,a=fit_stamp(m,i,j,r,2)
            ra,dec=WCS(h).all_pix2world(j+p[0],i+p[1],0)
            out.append(dict(i=i,j=j,radius=r,ra=float(ra),dec=float(dec),major=widths(p)[0],minor=widths(p)[1],
                      flux_nJy=g.sum()*10**((31.4-h['MAGZERO'])/2.5)))
    return out

if __name__=='__main__':
    save(base/'legacy.csv',catalog([r for r in read(base/'validation.csv') if float(r['radius'])>22 and r['sign']=='1']))
    save(base/'structure.csv',structure())
    save(base/'vis-116.csv',nearby_vis())
