from match import *
from astropy.time import Time
if __name__=='__main__':
    q=table('summary.csv')[6]
    g=table('gaia.csv')[0]
    a,b=[float(g[k]) for k in ['ra','dec']]
    rows=[]
    for day in sorted({r['day'] for r in records}):
        dt=Time(day).jyear-2016.
        p=dict(ra=a+float(g['pmra'])*dt/3600000/np.cos(np.deg2rad(b)),dec=b+float(g['pmdec'])*dt/3600000)
        rows.append(dict(epoch=day,**p,sep=coords([p]).separation(coords([q])).arcsec[0]))
    store('motion.csv',rows)
