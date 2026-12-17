"""Compare the northern component with actual compact profiles at nearby positions."""
from shape import *
from psf import models
from scipy.ndimage import shift
import shape
def reference(job):
    name,x,y,offset,width,w,label,ci,mag,sep=job
    u,v=round(x),round(y)
    start=offset+(v-24)*width*4
    n=48*width*4
    path=cache/f'{name}-{start}-{n}'
    assert hashlib.sha256(path.read_bytes()).hexdigest()==next(t['sha'] for t in table('psf.csv') if t['name']==name and int(t['label'])==int(label))
    arr=np.fromfile(path,dtype='>f4').reshape(48,width)[:,u-24:u+24]
    return arr,24+x-u,24+y-v
def widths(p):
    return 2.355*np.sqrt(np.linalg.eigvalsh([[p[2]**2,p[2]*p[3]*p[4]],[p[2]*p[3]*p[4],p[3]**2]]))
def gaussian(x,y,p):
    dx,dy,sx,sy,rho,amp=p[:6]
    a,b=(x-dx)/sx,(y-dy)/sy
    return amp*np.exp(-.5*(a*a+b*b-2*rho*a*b)/(1-rho*rho))
def simulate(t):
    x,y,m,p=stamps(t,100)
    use=(abs(x)<.4)&(y>-.8)&(y<.34)&np.isfinite(m)
    xx,yy=x[use],y[use]
    j,i=np.where(use)
    north=p[:6]
    south=p[6:12]
    mu=np.array([xx-north[0],yy-north[1],np.ones(len(xx))]).T
    cx,cy=np.linalg.lstsq(mu,np.c_[i,j],rcond=None)[0][-1]
    observed=widths(north)
    f=t['obs_id']+'_cat.ecsv'
    items=models(next(r for r in table('cameras.csv')+table('second-cameras.csv') if r['name']==f))
    rows=[]
    # Same pixel phase and trace separation as in the real pair. Controls overlap.
    coords=[(a,b) for a in range(-25,26,5) for b in range(-25,26,5) if 18<np.hypot(a,b)<=26 and (abs(a)>=16 or abs(b)>=22)]
    if t['filters']=='F200W':
        coords=[(a,b) for a in range(-64,65,12) for b in range(-60,61,12) if 40<np.hypot(a,b)<=68]
    for star in items:
        a,h,k=reference(star)
        sky=np.nanmedian(a)
        template=map_coordinates(np.nan_to_num(a-sky),[j-cy+k,i-cx+h],order=3)
        core=np.hypot(xx-north[0],yy-north[1])<.12
        template*=np.max(gaussian(xx[core],yy[core],north))/np.max(template[core])
        template[np.hypot(xx-north[0],yy-north[1])>.32]=0
        pair=template+gaussian(xx,yy,south)
        for ix,iy in coords:
            aa,bb=i+ix,j+iy
            if min(aa)<0 or min(bb)<0 or max(aa)>=m.shape[1] or max(bb)>=m.shape[0]:continue
            if min(np.hypot(x[bb,aa],y[bb,aa]))<.33 or min(np.hypot(x[bb,aa]-.093,y[bb,aa]+.45))<.33:continue
            background=m[bb,aa]
            if not np.all(np.isfinite(background)):continue
            test=fit_pair(xx,yy,pair+background)
            size=widths(test)
            rows.append(dict(program=t['proposal_id'],band=t['filters'],label=star[6],ix=ix,iy=iy,major=size[1],minor=size[0],area=np.prod(size),actual=np.prod(observed),larger=int(np.prod(size)>=np.prod(observed))))
    print(t['obs_id'],len(rows),sum(r['larger'] for r in rows),flush=True)
    return rows
if __name__=='__main__':
    q=table('trials.csv')[3]
    shape.ra,shape.dec=float(q['ra']),float(q['dec'])
    rows=[]
    for t in table('pair.csv'):
        if t['instrument_name']!='NIRCAM/IMAGE' or (t['proposal_id'],t['filters']) not in [('6036','F200W'),('6036','F410M'),('6480','F444W')]:continue
        rows.extend(simulate(t))
    store('injections.csv',rows)
