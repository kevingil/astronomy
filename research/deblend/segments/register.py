from cross import *
from collections import defaultdict
def analyze():
    c=SkyCoord(*targets['236'],unit='deg')
    beta=c.position_angle(SkyCoord(*targets['242'],unit='deg')).rad
    stars={t['id']:t for t in read('ref-objects.csv')}
    exposures={t['exposure']:t for t in read('centroids.csv') if t['objectid']=='171821_236' and t['filter'] in 'gi'}
    off=defaultdict(dict)
    for t in read('ref-meas.csv'):
        k=t['objectid']
        r=stars[k]
        e=t['exposure']
        if e not in exposures or t['flags']!='0' or t['ccdnum']!=exposures[e]['ccdnum']:continue
        dx=(float(t['ra'])-float(r['ra']))*3600*np.cos(np.radians(float(r['dec'])))
        dy=(float(t['dec'])-float(r['dec']))*3600
        off[e][k]=dx*np.sin(beta)+dy*np.cos(beta)
    out=[]
    for e,r in exposures.items():
        a=off[e]
        m=np.median(list(a.values()))
        out.append(dict(exposure=e,band=r['filter'],ccd=r['ccdnum'],n=len(a),median=m,along=float(r['along']),corrected=float(r['along'])-m))
    save('registered.csv',out)
    ctrl=[]
    for k in stars:
        z={}
        for f in 'gi':
            v=[off[e][k]-np.median([h for j,h in off[e].items() if j!=k]) for e,r in exposures.items() if r['filter']==f and k in off[e] and len(off[e])>=4]
            z[f]=np.median(v) if v else np.nan
            z[f+'n']=len(v)
        if min(z['gn'],z['in'])>=4:ctrl.append(dict(id=k,**z,delta=z['g']-z['i']))
    save('comparison.csv',ctrl)
    for f in 'gi':
        group=[r for r in out if r['band']==f]
        v=[r['corrected'] for r in group]
        print(f,len(group),min(r['n'] for r in group),max(r['n'] for r in group),min(v),np.median(v),max(v))
    print(len(ctrl),min(r['delta'] for r in ctrl),max(r['delta'] for r in ctrl))
if __name__=='__main__':analyze()
