from direct import *
from morph import fit_stamp,widths,stars
def measure():
    out=[]
    for key in ['VIS','Q1','Y','J','H']:
        m,h=uv.fits.getdata(uv.cache/(key+'.fits'),header=True)
        w=WCS(h)
        x,y=w.all_world2pix(ra,dec,0)
        j,i=int(round(x.item()+1.6)),int(round(y.item()-3))
        for r in [6,8,10]:
            for degree in [1,2]:
                ref=[widths(fit_stamp(m,v,u,r,degree)[0]) for u,v in stars]
                p,g,b,sse,a0=fit_stamp(m,i,j,r,degree)
                maj,minor=widths(p)
                u,v=w.all_pix2world(j+p[0],i+p[1],0)
                dx,dy=(ra-u)*np.cos(np.deg2rad(dec))*3600,(v-dec)*3600
                out.append(dict(band=key,radius=r,degree=degree,ra=float(u),dec=float(v),west=dx,north=dy,sep=np.hypot(dx,dy),major=maj,minor=minor,reference=np.median(ref),amplitude=p[2]))
    save('direct-fit.csv',out)
if __name__=='__main__':measure()
