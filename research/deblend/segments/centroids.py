from cross import *
from collections import Counter
def run():
    out=[]
    rows=read('nsc-measurements.csv')
    c=SkyCoord(*np.array([[float(t['ra']),float(t['dec'])] for t in rows]).T,unit='deg')
    p={k:SkyCoord(*pos,unit='deg') for k,pos in targets.items()}
    sep={k:c.separation(p[k]).arcsec for k in ['242','236','84','89']}
    dist=p['236'].separation(p['242']).arcsec
    for i,t in enumerate(rows):
        a,b=sep['242'][i],sep['236'][i]
        u=(dist*dist+b*b-a*a)/(2*dist)
        out.append(dict(**t,**{'d'+k:v[i] for k,v in sep.items()},along=u,across=np.sqrt(max(0,b*b-u*u))))
    save('centroids.csv',out)
    for parent in read('nsc-objects.csv'):
        sub=[t for t in out if t['objectid']==parent['id']]
        assert len(sub)==int(parent['ndet'])
        print(parent['id'],len(sub),*[round(min(t[k] for t in sub),3) for k in ['d242','d236','d84','d89']])
    pair=[t for t in out if t['objectid']=='171821_236']
    for f in 'grizYy':
        g=[t for t in pair if t['filter']==f]
        if not g:continue
        print(f,len(g),min(t['d242'] for t in g),sum(t['d242']<t['d236'] for t in g),*[round(np.median([float(t[k]) for t in g]),3) for k in ['d242','d236','along','across','fwhm','mag_auto']])
    print(len(set(t['exposure'] for t in pair)),Counter(t['flags'] for t in pair))
if __name__=='__main__':run()
