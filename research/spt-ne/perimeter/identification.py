"""Associate peaks and the older grid detection with photometric positions."""
from contrast import *
from astropy.coordinates import SkyCoord
def compare():
    m,h,w,pos=image('VIS')
    a,b=[w.all_pix2world(t[2],t[3],0) for t in pos]
    rows=[]
    def add(name,id,ra,dec,z=''):
        c=SkyCoord(float(ra),float(dec),unit='deg')
        u,v=[c.separation(SkyCoord(*q,unit='deg')).arcsec for q in [a,b]]
        if u<4:rows.append(dict(survey=name,id=id,ra=ra,dec=dec,z=z,foreground=u,background=v))
    for t in read('../../ab/catalog/catalog.csv'):
        if t['field']=='NE':add(t['survey'],t['id'],t['ra'],t['dec'],t['z'])
    for t in read('sky.csv')+read('prior-catwise.csv'):add(t['key'],t['id'],t['ra'],t['dec'],t.get('z',''))
    for t in read('../legacy.csv'):
        if t['id']=='17' and t['release']=='11':add('DR11',t['objid'],t['ra'],t['dec'])
    save('catalog-distances.csv',sorted(rows,key=lambda r:r['foreground']))
    t=read('../discoveries.csv')[17]
    print('prior match',SkyCoord(*a,unit='deg').separation(SkyCoord(float(t['ra']),float(t['dec']),unit='deg')).arcsec)
    # Locate the two positions relative to the published cluster lens panel.
    refs=read('../carbon/figure-matches.csv')
    p=np.array([[float(t[k]) for k in ['west','north','u','v','dx','dy']] for t in refs])
    A=np.column_stack([p[:,:2],np.ones(len(p))])
    fit=np.linalg.lstsq(A,p[:,2:4]+p[:,4:],rcond=None)[0]
    ref=read('../carbon/distance.csv')[0]
    w=WCS(fits.getheader(cache/'Q1.fits'))
    x,y=w.all_world2pix(float(ref['ra']),float(ref['dec']),0)
    for q in a,b:
        u,v=w.all_world2pix(*q,0)
        print('Fig8a extrapolated pixels',np.array([.1*(u-x),.1*(v-y),1])@fit)
if __name__=='__main__':compare()
