"""Fixed-coordinate level 2 event recheck and deep optical aperture controls."""
import gzip
from fetch import *
import numpy as np
from astropy.io import fits
from astropy.wcs import WCS

def write(name,rows):
    with open(name+'.csv','w') as f:
        w=csv.DictWriter(f,list(rows[0]),lineterminator='\n')
        w.writeheader()
        w.writerows(rows)

def neighbors(i):
    a,b=positions[keys[i]]
    for tag in ['ls_dr10.tractor','ls_dr11.tractor','des_dr2.main','wise','ps']:
        p=TEMP/(tag+str(i))
        if not p.exists():continue
        rows=read(p)
        ds=[]
        for r in rows:
            x,y=float(r.get('ra') or r['raStack']),float(r.get('dec') or r['decStack'])
            dx,dy=(x-a)*np.cos(np.deg2rad(b))*3600,(y-b)*3600
            ds.append((np.hypot(dx,dy),dx,dy))
        if ds:
            d,x,y=min(ds)
            yield tag,d,x,y

def check():
    results=[];summary=[];opt=[];near=[]
    for i in xids:
        k=keys[i]
        a,b=positions[k]
        parts=[]
        for idx,obs,file,sha in events():
            if idx!=i:continue
            path=TEMP/obs
            if not path.exists():print("MISSING",obs);continue
            raw=path.read_bytes()
            digest=hashlib.sha256(gzip.decompress(raw) if raw.startswith(b"\x1f\x8b") else raw).hexdigest()
            with fits.open(path) as f:
                h=f['EVENTS'].header
                data=f['EVENTS'].data
                assert str(h['OBS_ID'])==obs
                col=[data.columns.names.index(z)+1 for z in ('x','y')]
                w=WCS(naxis=2)
                for par in ['crval','cdelt','crpix','ctype']:
                    setattr(w.wcs,par,[h[dict(crval='TCRVL',cdelt='TCDLT',crpix='TCRPX',ctype='TCTYP')[par]+str(j)] for j in col])
                x,y=w.wcs_world2pix(a,b,1)
                dx,dy=(x-data['x'])*.492,(data['y']-y)*.492
                m=(data['energy']>=500)&(data['energy']<=7000)&np.isin(data['grade'],[0,2,3,4,6])&(np.hypot(dx,dy)<20)
                z=np.array([dx,dy,data['chipx'],data['chipy'],data['ccd_id'],data['energy']])[:,m]
                d=np.hypot(*z[:2])
                on=z[:,d<=2]
                edge=np.minimum(on[2:4]-.5,1024.5-on[2:4]).min(axis=0)
                parts.append(z)
                results.append(dict(name=k,obs=obs,date=h['DATE-OBS'],roll=round(h['ROLL_NOM'],2),
                    on=on.shape[1],off=int(sum((d>5)&(d<=12))),after_edge=int(sum(edge>=32)),
                    min_edge=min(edge,default=''),ccd='|'.join(str(int(v)) for v in np.unique(on[4])),
                    x=round(np.median(on[2]),1) if edge.size else '',y=round(np.median(on[3]),1) if edge.size else '',
                    filename=Path((TEMP/(obs+'.url')).read_text()).name,sha256=digest,original_sha_match=digest==sha if sha else ''))
        if not parts:continue
        for half,ls in [('early',parts[:len(parts)//2]),('late',parts[len(parts)//2:]),('all',parts)]:
            z=np.column_stack(ls)
            d=np.hypot(*z[:2])
            on=z[:,d<=2]
            off=sum((d>5)&(d<=12))
            edge=np.minimum(on[2:4]-.5,1024.5-on[2:4]).min(axis=0)
            peak=max((sum(np.hypot(z[0]-x,z[1]-y)<=2),x,y) for x in range(-15,16) for y in range(-15,16) if 4<=np.hypot(x,y)<=15)
            summary.append(dict(name=k,part=half,on=on.shape[1],off=off,expected=round(off*4/119,2),after_edge=sum(edge>=32),hard=sum(on[5]>=2000),
                east=round(on[0].mean(),3),north=round(on[1].mean(),3),max_other=peak[0],other_E=peak[1],other_N=peak[2]))
        for tag,dist,x,y in neighbors(i):
            near.append(dict(name=k,table=tag,arcsec=round(dist,3),east=round(x,3),north=round(y,3),on=sum(np.hypot(z[0]-x,z[1]-y)<=2)))
        for layer in ['ls-dr11','ls-dr10']:
            p=TEMP/(layer+str(i))
            if not p.exists():continue
            with fits.open(p) as f:
                data=f[0].data
                w=WCS(f[0].header).celestial
                x,y=w.world_to_pixel_values(a,b)
                yy,xx=np.indices(data.shape[-2:])
                for band,im in zip(f[0].header.get('BANDS','griz'),data):
                    def flux(u,v):
                        d=np.hypot(xx-u,yy-v)*.262
                        return np.sum(im[d<=1]-np.median(im[(d>1.5)&(d<2.5)]))
                    sky=np.array([flux(x+u,y+v) for u in range(-70,71,10) for v in range(-70,71,10) if np.hypot(u,v)>17])
                    sky=sky[np.isfinite(sky)]
                    if not len(sky) or not np.std(sky):continue
                    s=flux(x,y)
                    mad=np.median(abs(sky-np.median(sky)))*1.4826
                    if mad>0:
                        opt.append(dict(name=k,layer=layer,band=band,flux=round(float(s),5),contrast=round((s-np.median(sky))/mad,2),controls_ge=sum(sky>=s),controls=len(sky)))
    for name,rows in [('events',results),('xsummary',summary),('optical',opt),('nearby',near)]:
        if rows:write(name,rows)
if __name__=='__main__':check()
