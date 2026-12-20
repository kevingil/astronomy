"""Search additional public MUSE single-block products and rank by independent depth."""
from survey import *
from inventory import requests,io,csv,hashlib
from collections import defaultdict
import numpy as np
def fetch():
    q="""SELECT obs_id,obs_release_date,target_name,s_ra,s_dec,t_exptime,t_min,t_max,access_url,obs_collection,proposal_id,em_min,em_max FROM ivoa.ObsCore WHERE instrument_name='MUSE' AND dataproduct_type='cube' AND obs_collection='MUSE' AND obs_release_date >= '2025-10-01' AND obs_release_date < '2026-12-17' AND t_exptime>=900 ORDER BY obs_release_date DESC"""
    r=requests.get('https://archive.eso.org/tap_obs/sync',params=dict(REQUEST='doQuery',LANG='ADQL',QUERY=q,FORMAT='csv',MAXREC=50000),timeout=100)
    r.raise_for_status()
    rows=list(csv.DictReader(io.StringIO(r.text)))
    assert rows and rows[0]['target_name'] and len(rows)<50000
    save('eso-query.csv',[dict(url=r.url,sha=hashlib.sha256(r.content).hexdigest(),rows=len(rows))])
    save('eso.csv',rows)
    return rows
def shortlist(rows):
    fields=defaultdict(list)
    for t in rows:
        if not t['s_ra'] or not t['s_dec'] or not t['obs_id'].isdigit():continue
        fields[t['target_name']].append(t)
    out=[]
    for name,group in fields.items():
        dates=sorted({int(float(t['t_min'])) for t in group})
        if len(dates)<2:continue
        a,b=np.median([[float(t['s_ra']),float(t['s_dec'])] for t in group],axis=0)
        keep=[r for r in group if np.hypot((float(r['s_ra'])-a)*np.cos(np.deg2rad(b)),float(r['s_dec'])-b)*3600<6]
        if len(keep)<3:continue
        perday=defaultdict(float)
        for r in keep:perday[int(float(r['t_min']))]+=float(r['t_exptime'])
        if len(perday)<2:continue
        value=np.cumsum([perday[d] for d in sorted(perday)])
        idx=int(np.argmax(np.minimum(value,value[-1]-value)))
        out.append(dict(target=name,ra=a,dec=b,products=len(keep),nights=len(perday),total=round(value[-1],1),min_seconds=round(min(value[idx],value[-1]-value[idx]),1),
                       through_mjd=sorted(perday)[idx],latest=max(t['obs_release_date'] for t in keep)[:10],ids=' '.join(t['obs_id'] for t in keep)))
    save('groups.csv',sorted(out,key=lambda t:-t['min_seconds']))
if __name__=='__main__':shortlist(fetch())
