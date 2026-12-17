"""Find Euclid VIS peaks and tabulate proximity to catalogs and other maxima."""
import sys
sys.path.insert(0,'../spt-ne')
from retrieve import *
from scipy.ndimage import gaussian_filter,maximum_filter
from scipy.stats import median_abs_deviation as mad
from scipy.spatial import cKDTree
from astropy.wcs import WCS
from pathlib import Path
fields={'NE':(62.814926,-48.315190,'spt-ne','', 'ne'),'SW':(62.798511,-48.327225,'spt-core','SW-','core')}
def field(key):
    a,b,name,prefix,ids=fields[key]
    return a,b,cache.parent/name,prefix,read(base/f'../ab/muse/{ids}-offsets.csv')
def select(key):
    a,b,dir,prefix,_=field(key)
    m,h=fits.getdata(dir/(prefix+'VIS.fits'),header=True)
    w=WCS(h).celestial
    def project(u,v):
        return np.array([(a-u)*3600*np.cos(np.deg2rad(b)),(v-b)*3600]).T
    catalogs=[t for t in read(base/'../ab/catalog/catalog.csv') if t['field']==key]
    cat=cKDTree(project(*np.array([[float(t['ra']),float(t['dec'])] for t in catalogs]).T))
    dr=fits.getdata(cache/'prior-tractorDR11')
    dr=dr[dr['brick_primary']]
    tractor=cKDTree(project(dr['ra'],dr['dec']))
    peaks=[]
    for sig in (1,1.8):
        z=gaussian_filter(m,sig)-gaussian_filter(m,6)
        noise=mad(z.ravel(),nan_policy='omit',scale='normal')
        y,x=np.where((z>3.25*noise)&(z==maximum_filter(z,7)))
        ra,dec=w.all_pix2world(x,y,0)
        for u,v,t,p,q,xx,yy in zip(ra,dec,z[y,x]/noise,*project(ra,dec).T,x,y):
            if max(abs(p),abs(q))>31:continue
            peaks.append(dict(field=key,x=p,y=q,ra=u,dec=v,px=xx,py=yy,scale=sig,contrast=t))
    allpeaks=[]
    for t in sorted(peaks,key=lambda r:-r['contrast']):
        if any((r['x']-t['x'])**2+(r['y']-t['y'])**2<.36**2 for r in allpeaks):continue
        pos=[t['x'],t['y']]
        d,i=cat.query(pos)
        f,j=tractor.query(pos)
        t.update(id=len(allpeaks),survey=catalogs[i]['survey'],label=catalogs[i]['id'],sep=d,dr11=dr['objid'][j],d11=f,usable=int(max(abs(t['x']),abs(t['y']))<27.8))
        allpeaks.append(t)
    save(key+'-positions.csv',allpeaks)
    print(key,len(allpeaks),sum(r['usable'] for r in allpeaks),sum(r['usable'] for r in allpeaks if min(r['sep'],r['d11'])>.65))
if __name__=='__main__':
    for key in fields:select(key)
