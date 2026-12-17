from direct import *
from scipy.stats import median_abs_deviation as mad
def run():
    reg=read('registration.csv')
    lines=read('gas.csv')
    centers=[]
    vis=[r for r in read('direct-fit.csv') if r['band']=='VIS']
    src=np.median([[float(t[k]) for k in ['west','north']] for t in vis],axis=0)
    for j in range(4):
        t=next(t for t in lines if int(t['block'])==j and t['line']=='CIII1907')
        offset=np.array([float(t['west'])-.05,float(t['north'])+.27])
        refs=np.array([[float(r[k]) for k in ['dx','dy']] for r in reg if int(r['block'])==j and r['target']=='0'])
        target=next(r for r in reg if int(r['block'])==j and r['target']=='1')
        x,y=np.median(refs,axis=0)
        u,v=mad(refs,axis=0,scale='normal')
        dx,dy=offset-[x,y]
        centers.append(dict(block=j,count=len(refs),xshift=x,yshift=y,xmad=u,ymad=v,ra=ra-dx/3600/np.cos(np.deg2rad(dec)),dec=dec+dy/3600,sep=np.linalg.norm(src-[dx,dy]),continuum_sep=np.linalg.norm(offset-[float(target['west'])+float(target['dx']),float(target['north'])+float(target['dy'])])))
    save('position.csv',centers)
    r,d=np.median([[t['ra'],t['dec']] for t in centers],axis=0)
    z=np.median([float(t['free_z']) for t in lines if t['line']=='CIII1907'])
    c=SkyCoord(r,d,unit='deg')
    save('distance.csv',[dict(ra=r,dec=d,z=z,luminosity_Gpc=Planck18.luminosity_distance(z).value/1.e3,comoving_Gpc=Planck18.comoving_distance(z).value/1.e3,lookback_Gyr=Planck18.lookback_time(z).value,scale_kpc_arcsec=Planck18.kpc_proper_per_arcmin(z).value/60,sep=c.separation(SkyCoord(float(vis[0]['ra']),float(vis[0]['dec']),unit='deg')).arcsec)])
if __name__=='__main__':run()
