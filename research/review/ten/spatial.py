"""Independent stack photometry and R-band comparison at the X-ray centroids."""
from xcheck import *
def phot():
    results=[]
    for i in xids:
        a,b=positions[keys[i]]
        z=next(t for t in read(Path('xsummary.csv')) if t['name']==keys[i] and t['part']=='all')
        dx,dy=float(z['east']),float(z['north'])
        for survey in ['PS1','ls-dr11']:
            for band in ('grizy' if survey=='PS1' else 'griz'):
                p=TEMP/(f'psimg{i}{band}' if survey=='PS1' else f'ls-dr11{i}')
                if not p.exists():continue
                with fits.open(p) as h:
                    f=next(t for t in h if t.data is not None)
                    w=WCS(f.header).celestial
                    if f.data.ndim==3:
                        im=f.data['griz'.index(band)]
                    else:im=f.data
                    if not np.any(np.isfinite(im)&(im!=0)):continue
                    x,y=w.world_to_pixel_values(a,b)
                    u,v=w.world_to_pixel_values(a+dx/(3600*np.cos(np.deg2rad(b))),b+dy/3600)
                    scale=3600*np.sqrt(abs(np.linalg.det(w.pixel_scale_matrix)))
                    yy,xx=np.indices(im.shape)
                    def flux(x0,y0):
                        r=np.hypot(xx-x0,yy-y0)*scale
                        d=im[r<1]
                        sky=im[(r>=1.5)&(r<2.5)]
                        if not np.isfinite(d).all() or not np.isfinite(sky).all():return np.nan
                        return d.sum()-len(d)*np.median(sky)
                    ctrl=np.array([flux(x+j,y+k) for j in range(-70,71,10) for k in range(-70,71,10) if np.hypot(j,k)>17])
                    ctrl=ctrl[np.isfinite(ctrl)]
                    if len(ctrl)<50:continue
                    mid=np.median(ctrl)
                    mad=1.4826*np.median(abs(ctrl-mid))
                    if mad<=0:continue
                    results.append(dict(name=keys[i],survey=survey,band=band,nominal=round((flux(x,y)-mid)/mad,2),centroid=round((flux(u,v)-mid)/mad,2),controls_ge=sum(ctrl>=flux(u,v)),controls=len(ctrl)))
    write('photometry',results)

def sky():
    rows=[]
    for t in read(Path('alignment.csv')):
        if t['name']!=keys[5]:continue
        p=TEMP/t['obs'];a,b=positions[keys[5]]
        e,n=float(t['east']),float(t['north'])
        with fits.open(p) as h:
            w=WCS(h['DATA'].header)
            wave=w.spectral.pixel_to_world_values(np.arange(len(h['DATA'].data)))*1e10
            xx,yy=w.celestial.world_to_pixel_values(a+e/3600/np.cos(np.deg2rad(b)),b+n/3600)
            j,i=np.indices(h['DATA'].data.shape[1:])
            for wl in [5578.28,5632.2,7382.5]:
                u=abs(wave-wl)
                m=np.nanmean(h['DATA'].data[u<=3.125],axis=0)-np.nanmedian(h['DATA'].data[(u>=8)&(u<=20)],axis=0)
                def measure(x,y):
                    r=np.hypot(i-x,j-y)*.2
                    return np.nanmean(m[r<=.45])-np.nanmedian(m[(r>=1)&(r<=1.6)])
                value=measure(xx,yy)
                bg=[measure(x,y) for x in range(8,27,3) for y in range(8,27,3) if np.hypot(x-xx,y-yy)>5]
                rows.append(dict(obs=t['obs'],wl=wl,signal=round(value,3),controls_ge=sum(bg>=value),controls=len(bg)))
    write('sky',rows)
if __name__=='__main__':
    phot()
    sky()
