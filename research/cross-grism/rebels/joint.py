from native import *
from scipy.optimize import least_squares
from astropy.cosmology import Planck18
from collections import defaultdict
def solve(t,q,image):
    axis=t['grism'][-1]
    a,b=center(t,q,1)
    other=table('trials.csv')[0]
    u,v=center(t,other,1)
    if axis=='C':a,b,u,v=b,a,v,u
    y,x=np.mgrid[-11:11.1:.5,-11:11.1:.5]
    ok=np.isfinite(image)&(np.hypot(x,y)<10.2)
    bg=np.median(image[ok])
    rms=mad(image[ok],scale='normal')
    im=(image-bg)/rms
    def peak(p):
        dx,dy,h,s,r=p
        return h*np.exp(-.5*(((x-dx)/s)**2+((y-dy)/r)**2))
    def resid(p):return (peak(p[:5])+peak(p[5:10])+p[-1]-im)[ok]
    low=[];high=[];start=[]
    for dx,dy in [(0,0),(u-a,v-b)]:
        low.extend([dx-2,dy-2,0,.75,.75])
        high.extend([dx+2,dy+2,200,3.8,3.8])
        start.extend([dx,dy,max(1,np.nanmax(im[np.hypot(x-dx,y-dy)<1.5])),1.5,1.5])
    p=least_squares(resid,start+[0],bounds=(low+[-4],high+[4]),loss='soft_l1',f_scale=1.8).x
    return p
def geometry(q,i,shifts):
    x0,y0,l=[float(q[k]) for k in ['x','y','wave']]
    def resid(p):
        x,y,z=p
        out=[]
        for a in 'RC':
            u,v=project(x0+x,y0+y,l+z*.001,a)
            r,s=project(x0,y0,l,a)
            dx,dy=shifts[a]
            out.extend([u-r-dx,v-s-dy])
        return out
    opt=least_squares(resid,[0,0,0])
    dx,dy,dl=opt.x
    ra,dec=ref.all_pix2world(x0+dx,y0+dy,0)
    redshift=(l+dl*.001)/.500824-1
    return dict(id=i,ra=float(ra),dec=float(dec),z=redshift,wave=l+dl*.001,rms_pix=np.sqrt(np.mean(opt.fun**2)),luminosity_Gpc=Planck18.luminosity_distance(redshift).value/1000)
if __name__=='__main__':
    rows=[];fits_out=[]
    q=table('trials.csv')[3]
    for stage in ['early','late','joint','vis2']:
        shifts=defaultdict(dict)
        for axis in 'RC':
            if stage=='vis2' and axis=='C':continue
            subset=select(groups[stage] if stage in ('early','late') else (groups['independent'] if stage=='vis2' else groups['early']+groups['late']))
            images=[];seps=[]
            for t in subset:
                if t['grism'][-1]!=axis:continue
                r=next(j for j in table('strips.csv') if j['name']==t['name'])
                a,dq=data(r)
                a[(dq&1!=0)|(~np.isfinite(a))|(a==0)]=np.nan
                images.append(draw(t,q,1,a,int(r['lo'])))
                seps.append(np.array(center(t,table('trials.csv')[0],1))-center(t,q,1))
                record=t
            p=solve(record,q,np.nanmedian(images,axis=0))
            for j,i in [(0,3),(5,0)]:
                along,across,h,s,w=p[j:j+5]
                diff=np.array([along,across] if axis=='R' else [across,along])-(np.median(seps,axis=0) if i==0 else 0)
                shifts[i][axis]=diff
                fits_out.append(dict(stage=stage,axis=axis,id=i,along=along,across=across,height=h,sigma_wave=s,sigma_cross=w,dx=diff[0],dy=diff[1]))
        if stage!='vis2':
            for i in [0,3]:rows.append(dict(stage=stage,**geometry(table('trials.csv')[i],i,shifts[i])))
    store('centers.csv',fits_out)
    store('joint.csv',rows)
    psf=[]
    for name in sorted(set(t['name'] for t in table('psf.csv'))):
        a=np.array([[float(r[k]) for k in ('major','minor')] for r in table('psf.csv') if r['name']==name])
        psf.append(dict(name=name,count=len(a),major=np.median(a[:,0]),minor=np.median(a[:,1]),area_min=np.min(np.prod(a,axis=1)),area_max=np.max(np.prod(a,axis=1))))
    store('reference.csv',psf)
