from companions import *
from astropy.wcs import WCS
from scipy.ndimage import map_coordinates
def layers(j):
    w,a,p=load(j,7050)
    u,v=centerof(target,p)+[1.05,.2]
    i,h=int(round(v)),int(round(u))
    d=a[:,i-30:i+31,h-20:h+69].astype(float)
    side=(abs(w-7057.0)>12)&(abs(w-7057.0)<21)
    cont=np.nanmedian(d[side],axis=0)
    narrow=(w>7056.8)&(w<7062.1)
    broad=(w>7049.9)&(w<7063.5)
    yy,xx=np.mgrid[-22:23,-14:58]
    out=[]
    for mask in [narrow,broad]:
        z=np.sum(d[mask]-cont,axis=0)*1.25
        out.append(map_coordinates(z,[yy+30+v-i,xx+20+u-h],order=1))
    return out
def optical():
    t=target
    u=float(t['ra'])-.21/2394
    v=float(t['dec'])+.04/3600
    out=[]
    for band in ['VIS','Q1','Y','J','H']:
        d,h=fits.getdata(cache/(band+'.fits'),header=True)
        w=WCS(h).celestial
        a,b=w.all_world2pix(u,v,0)
        yy,xx=np.mgrid[-40:41,-40:41]
        i,j=int(np.rint(b)),int(np.rint(a))
        img=d[i-40:i+41,j-40:j+41].astype(float)
        x,y=(xx+j-a)*.1,(yy+i-b)*.1
        r=np.hypot(x,y)
        for rad in [.25,.4]:
            on=r<rad
            fit=(r>rad+.1)&(r<rad+.55)
            cols=np.stack([x**0,x,y,x*x,x*y,y*y],axis=2)
            resid=img-cols@np.linalg.lstsq(cols[fit],img[fit],rcond=None)[0]
            out.append(dict(band=band,radius=rad,delta=resid[on].sum(),scatter=mad(resid[fit],scale='normal'),n=on.sum(),local=img[on].mean(),relative=resid[on].mean()/img[on].mean()))
    save('light.csv',out)
if __name__=='__main__':
    optical()
    with ThreadPoolExecutor(2) as pool:z=np.array(list(pool.map(layers,range(4))))
    np.savez_compressed('field.npz',early=z[:2].mean(0).astype('f'),late=z[2:].mean(0).astype('f'))
    for name,m in [('early',z[:2].mean(0)),('late',z[2:].mean(0))]:
        y,x=np.mgrid[-22:23,-14:58]*.2
        for k in [0,1]:
            im=gaussian_filter(m[k],1.25)
            peak=(maximum_filter(im,5)==im)&(im>3*mad(im.ravel(),scale='normal'))
            print(name,k,sorted([(round(float(im[i]),2),round(float(x[i]),2),round(float(y[i]),2)) for i in zip(*np.where(peak))],reverse=True)[:9])
