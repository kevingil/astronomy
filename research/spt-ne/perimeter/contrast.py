"""Optical foreground morphology with alternative background estimates and field stars."""
from examine import *
from morph import fit_stamp,widths,stars,Planck18
from scipy.ndimage import map_coordinates
from fit import centroid
def image(band):
    m,h=fits.getdata(cache/f'{band}.fits',header=True)
    w=WCS(h)
    pos=[]
    for idx in [242,236]:
        t=next(r for r in read('neighbors.csv') if r['id']==str(idx))
        x,y=np.rint(w.all_world2pix(float(t['ra']),float(t['dec']),0)).astype(int)
        p=fit_stamp(m,y,x,5)[0]
        pos.append((x,y,x+p[0],y+p[1]))
    return m,h,w,pos
def estimate():
    out=[]
    for band in ['VIS','Q1']:
        m,h,w,pos=image(band)
        x,y,_,_=pos[0]
        _,_,u,v=pos[1]
        yy,xx=np.mgrid[-14:15,-14:15]
        scale=10**((31.4-h['MAGZERO'])/2.5)
        d=m[y+yy,x+xx]
        for shift in [None,-.25,0,.25]:
            if shift is None:q=d
            else:
                mirror=map_coordinates(m,[2*(v+shift)-y-yy,2*(u+shift)-x-xx],order=3)
                q=d-mirror
            for r in [4,5,6]:
                for degree in ([2] if shift is None else [1,2]):
                    p,g,b,e,a=fit_stamp(q,14,14,r,degree)
                    ps=np.array([widths(fit_stamp(m,j,i,r,degree)[0]) for i,j in stars])
                    w1,w2=widths(p)
                    ra,dec=w.all_pix2world(x+p[0],y+p[1],0)
                    out.append(dict(band=band,background='quadratic' if shift is None else 'rotated',shift=shift,radius=r,degree=degree,ra=ra,dec=dec,
                                    major=w1,minor=w2,control=np.median(ps),upper=ps.max(),nJy=g.sum()*scale,dx=p[0],dy=p[1]))
    save('size.csv',out)
    z=.32048
    print('Planck18',Planck18.luminosity_distance(z),Planck18.comoving_distance(z),Planck18.lookback_time(z),Planck18.kpc_proper_per_arcmin(z)/60)
def locations():
    data=np.load(cache/'perimeter-lines.npz')
    y,x=np.mgrid[-27:28,-27:28]*.1
    row=read('results.csv')[0]
    m,h,w,pos=image('VIS')
    fg,bg=[w.all_pix2world(t[2],t[3],0) for t in pos]
    def xy(ra,dec):
        return np.array([(float(row['ra'])-ra)*3600*np.cos(np.deg2rad(dec)),(dec-float(row['dec']))*3600])
    a=xy(*fg)
    b=xy(*bg)
    out=[]
    for stage in ['early','later','both']:
        for name in ['OII','Hb','weak','OIII','Ha']:
            d=data[f'0-{name}-{stage}']
            u,v,s,amp,level=centroid(d,x,y)
            out.append(dict(stage=stage,line=name,west=u,north=v,sigma=s,amp=amp,fg_distance=np.hypot(*(a-[u,v])),bg_distance=np.hypot(*(b-[u,v]))))
    save('positions.csv',out)
    print('VIS centers',fg,bg,a,b,np.hypot(*(a-b)))
if __name__=='__main__':estimate();locations()
