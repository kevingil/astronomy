from prepare import *
from astropy.coordinates import SkyCoord
def coords(q):
    return SkyCoord([float(t['ra']) for t in q],[float(t['dec']) for t in q],unit='deg')
if __name__=='__main__':
    trials=[dict(t,branch=name) for name in ['tests','blue-results','uv-results'] for t in read(name+'.csv')]
    rows=[]
    for r in trials:
        if r['branch']=='uv-results':r['neighbor']=r['label']
        hit={k:r[k] for k in ('branch','id','sign','ra','dec','z','sep','neighbor','repeat')}
        for catalog,key,z in [('alt','id','z'),('simbad','main_id','rvz_redshift')]:
            src=read(catalog+'.csv')
            dist=coords(src).separation(coords([r])).arcsec
            j=np.argmin(dist)
            hit.update({catalog+'_label':src[j][key],catalog+'_sep':dist[j],catalog+'_z':src[j][z]})
        rows.append(hit)
    if rows:save('cross.csv',rows)
