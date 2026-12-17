"""Hold the position, sign and Balmer choice fixed and shift the redshift in later data."""
from line_search import *
from scipy.ndimage import maximum_filter1d
from astropy.cosmology import Planck18
def stats(i):
    ts=[t for t in read('results.csv') if t['idx']==str(i)]
    if not ts:return []
    p,w,v,d,mask,xy=filtered(i,'late')
    rows=[]
    for t in ts:
        q=d[:,int(t['late_y']),int(t['late_x'])]*int(t['sign'])
        scores=[q]
        for line in [rest[1],rest[int(t['balmer'])]]:
            predicted=np.rint((v*line/rest[0]-v[0])/(v[1]-v[0])).astype(int)
            m=maximum_filter1d(np.nan_to_num(q,nan=-np.inf),size=3)[predicted.clip(0,len(v)-1)]
            m[(predicted<1)|(predicted>=len(v)-1)]=np.nan
            scores.append(m)
        scaled=np.min(np.array(scores)/np.array([[4],[2],[2]]),axis=0)
        loc=np.argmin(abs(v-rest[0]*(1+float(t['z']))))
        assert (scaled[loc]>=1)==bool(int(t['repeat']))
        alt=scaled[np.isfinite(scaled)&(abs(np.arange(len(v))-loc)>15)]
        rows.append(dict(idx=i,x=t['x'],y=t['y'],sign=t['sign'],z=t['z'],repeat=t['repeat'],score=round(scaled[loc],4),
                    available=len(alt),passed=sum(alt>=1),as_strong=sum(alt>=scaled[loc]) if np.isfinite(scaled[loc]) else ''))
    return rows
if __name__=='__main__':
    rows=[r for i in range(20) for r in stats(i)]
    save('shifted.csv',rows)
    out=[]
    for i in [4,8]:
        a=[float(t['z']) for t in read('native.csv') if t['idx']==str(i) and t['line']=='OIII']
        z=np.mean(a)
        v=load(i,'early')[-1]
        dz=(v[1]-v[0])/rest[0]
        for mode,t in [('minus',z-dz),('center',z),('plus',z+dz)]:
            out.append(dict(idx=i,shift=mode,z=t,channel_dz=dz,luminosity_Gpc=Planck18.luminosity_distance(t).value/1000,
                comoving_Gpc=Planck18.comoving_distance(t).value/1000,lookback_Gyr=Planck18.lookback_time(t).value,
                proper_kpc_per_arcsec=Planck18.kpc_proper_per_arcmin(t).value/60))
    save('distance.csv',out)
