from inventory import *
from astropy.coordinates import SkyCoord,search_around_sky
import astropy.units as u

if __name__=='__main__':
    r=[t for t in read('observations.csv') if t['dataproduct_type']=='cube' and '-o' in t['obs_id'] and t['s_ra'] and t['s_dec'] and float(t['t_exptime'] or 0)>=900]
    c=SkyCoord([float(t['s_ra']) for t in r],[float(t['s_dec']) for t in r],unit='deg')
    rows=[]
    for i,j,d,_ in zip(*search_around_sky(c,c,1.1*u.arcsec)):
        t,m=r[i],r[j]
        gap=float(m['t_min'])-float(t['t_max'])
        if gap<.5 or t['filters'].split(';')[-1][0:4]!=m['filters'].split(';')[-1][0:4] or 'PRISM' in t['filters']:continue
        rows.append(dict(target=t['target_name'],other=m['target_name'],ra=t['s_ra'],dec=t['s_dec'],sep=round(d.arcsec,3),early=t['obs_id'],late=m['obs_id'],gap=round(gap,2),min_seconds=min(float(t['t_exptime']),float(m['t_exptime']))))
    rows.sort(key=lambda t:-t['min_seconds'])
    save('pairs.csv',rows)
