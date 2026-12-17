"""Measure compact light against empirical, flux-scaled point-source controls."""
from catalogue import *
from morph import fit_stamp,widths,stars
from scipy.stats import median_abs_deviation as mad
def controls(x,y):
    # Match the gradient of the dominant neighbour in radial distance.
    t=read('../NE-positions.csv')
    X,Y=np.array([[int(r['px']),int(r['py'])] for r in t]).T
    u,v=X[22],Y[22]
    rad=np.hypot(x-u,y-v)
    for theta in np.linspace(0,2*np.pi,90,endpoint=False):
        j,i=np.rint([u+rad*np.cos(theta),v+rad*np.sin(theta)]).astype(int)
        if np.min(np.hypot(X-j,Y-i))>=11:yield j,i
def run():
    out=[]
    detail=[]
    for band in ['VIS','Q1','Y','J','H']:
        optical=band in ['VIS','Q1']
        m,h=fits.getdata(cache/(band+'.fits'),header=True)
        j,i=np.rint(WCS(h).all_world2pix(a,b,0)).astype(int)
        scale=10**((31.4-h['MAGZERO'])/2.5)
        for r in ([5,6,7] if optical else [7,9,11]):
            p,g,bg,sse,stamp=fit_stamp(m,i,j,r)
            width=np.sqrt(widths(p).prod())
            tests=[]
            for x,y in (stars if optical else stars[:2]):
                ps,gs,bs,ss,d=fit_stamp(m,y,x,r)
                patch=(d-bs)*(g.sum()/gs.sum())
                results=[]
                for u,v in controls(j,i):
                    src=m[v-r:v+r+1,u-r:u+r+1]+patch
                    f,gsim,_,_,_=fit_stamp(src,r,r,r)
                    results.append([np.sqrt(widths(f).prod()),gsim.sum()*scale])
                z=np.array(results)
                detail.append(dict(band=band,radius=r,x=x,y=y,reference=np.sqrt(widths(ps).prod()),positions=len(z),
                                    median=np.median(z[:,0]),upper=np.max(z[:,0]),over=sum(z[:,0]>=width),
                                    flux_scatter=mad(z[:,1],scale='normal')))
                tests.extend(results)
            z=np.array(tests)
            out.append(dict(band=band,radius=r,dx=p[0]*.1,dy=p[1]*.1,major=widths(p)[0],minor=widths(p)[1],
                            width=width,control=np.median(z[:,0]),maximum=z[:,0].max(),over=sum(z[:,0]>=width),n=len(z),
                            flux_nJy=g.sum()*scale,scatter=mad(z[:,1],scale='normal')))
            print(band,r,np.round([width,np.median(z[:,0]),z[:,0].max(),g.sum()*scale,mad(z[:,1],scale='normal')],4),sum(z[:,0]>=width),len(z),flush=True)
    save('imaging.csv',out)
    save('injections.csv',detail)
if __name__=='__main__':run()
