from host226 import *
from astropy.coordinates import SkyCoord
def closest():
    r,d=coord(u,v)
    target=SkyCoord(r,d,unit='deg')
    def nearest(label,a,b,ids):
        sep=target.separation(SkyCoord(np.asarray(a,float),np.asarray(b,float),unit='deg')).arcsec
        j=sep.argmin()
        return dict(source=label,id=ids[j],ra=a[j],dec=b[j],sep=sep[j],n=len(sep))
    results=[]
    for name,f,key in [('NED','../isolated/evidence/ned.csv','main_id'),('SIMBAD','../isolated/evidence/simbad.csv','main_id'),('DR1 MER','../../deblend/segments/NE-mer.csv','object_id'),('Visible peaks','../../deblend/NE-positions.csv','id')]:
        a=read(f)
        results.append(nearest(name,*[[t[i] for t in a] for i in ('ra','dec',key)]))
    a=read(epochs/'q1-field.csv')
    for j in ['00','01','02']:
        b=[r for r in a if r['dither']==j]
        results.append(nearest('VIS Q1 '+j,*[[t[i] for t in b] for i in ('ALPHA_J2000','DELTA_J2000','NUMBER')]))
    t=fits.getdata(cache/'prior-tractorDR11')
    t=t[t['brick_primary']]
    results.append(nearest('DR11',t['ra'],t['dec'],t['objid']))
    return results
if __name__=='__main__':
    print(coord(u,v))
    save('sources.csv',closest())
