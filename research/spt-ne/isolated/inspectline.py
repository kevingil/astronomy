from feature import *
from astropy.wcs import WCS
from scipy.ndimage import zoom
def view():
    t=read('results.csv')[379]
    u=float(t['ra'])-.21/2394
    v=float(t['dec'])+.04/3600
    for band in ['VIS','Q1','Y','J','H']:
        d,h=fits.getdata(cache/(band+'.fits'),header=True)
        w=WCS(h).celestial
        i,j=w.all_world2pix(u,v,0)
        y,x=np.indices(d.shape);dist=np.hypot(x-i,y-j)
        r=dist<3
        a=(dist>5)&(dist<9)
        print(band,i,j,d[r].mean(),np.median(d[a]),np.std(d[a]),np.nanmax(d[r]))
if __name__=='__main__':view()
