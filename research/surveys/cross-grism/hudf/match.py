from prep import *
from astropy.coordinates import SkyCoord
def coords(q):return SkyCoord([float(t['ra']) for t in q],[float(t['dec']) for t in q],unit='deg')
if __name__=='__main__':
    trials=table('trials.csv')
    cats=table(folder/'catalog.csv')
    rows=[]
    for name in sorted(set(t['name'] for t in cats)):
        sub=[t for t in cats if t['name']==name]
        idx,sep,_=coords(trials).match_to_catalog_sky(coords(sub))
        for r,i,s in zip(trials,idx,sep):rows.append(dict(trial=r['id'],sep=s.arcsec,**sub[i]))
    store('matches.csv',rows)
    sim=table(folder/'sim0')
    d=coords(sim).separation(coords(trials)).arcsec
    store('known.csv',[dict(sep=v,**t) for v,t in sorted(zip(d,sim),key=lambda pair:pair[0]) if v<1])
