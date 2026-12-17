from obtain import *
from scipy.ndimage import gaussian_filter,maximum_filter
from scipy.spatial import cKDTree
from scipy.stats import median_abs_deviation as mad
def sample():
    cat=fits.getdata(cache/'prior-tractorDR11')
    m,h=fits.getdata(cache/'VIS.fits',header=True)
    w=WCS(h).celestial
    x,y=w.all_world2pix(cat['ra'],cat['dec'],0)
    smooth=gaussian_filter(m,.9)
    thresh=5*mad(smooth.ravel(),scale='normal',nan_policy='omit')
    i,j=np.where((smooth==maximum_filter(smooth,5))&(smooth>thresh))
    tree=cKDTree(np.stack([j,i],axis=1))
    rows=[]
    for k in np.where((x>15)&(x<805)&(y>15)&(y<805)&cat['brick_primary'])[0]:
        t=cat[k]
        d,idx=tree.query([x[k],y[k]])
        if d>8:continue
        rows.append(dict(objid=t['objid'],kind=t['type'],snr=t['flux_r']*np.sqrt(t['flux_ivar_r']),blend=t['fracflux_r'],dx=(j[idx]-x[k])*.1,dy=(i[idx]-y[k])*.1,sep=d*.1))
    save('registration.csv',rows)
if __name__=='__main__':sample()
