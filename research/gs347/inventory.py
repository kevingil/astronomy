"""Check the GS347 overlap with actual MUSE raw files and MAST metadata."""
import sys,json
sys.path.insert(0,'../spt-ne')
from retrieve import *
from prior import make
a,b=53.0791316,-27.8663276
def probe(t):
    u=t['access_url'].split('ID=')[-1]
    url=make('https://dataportal.eso.org/dataPortal/soda/sync',ID=u,CIRCLE=f'{a} {b} 0.0007',BAND='7.4e-7 7.41e-7')
    r=requests.get(url,timeout=50)
    r.raise_for_status()
    with fits.open(io.BytesIO(r.content)) as hd:
        h=hd[0].header
        raw=' '.join(h[k] for k in h if k.startswith('PROV'))
        assert raw
        w=WCS(hd['DATA'].header)
        return dict(t,raw=raw,scale=w.celestial.pixel_scale_matrix[1,1]*3600,valid=np.isfinite(hd['DATA'].data).mean(),
                    url=url,sha=hashlib.sha256(r.content).hexdigest())

def mast():
    req=dict(service='Mast.Caom.Cone',params=dict(ra=a,dec=b,radius=.0005),format='json',pagesize=5000,page=1)
    url=make('https://mast.stsci.edu/api/v0/invoke',request=json.dumps(req))
    r=requests.get(url,timeout=120)
    r.raise_for_status()
    out=r.json()
    assert out['status']=='COMPLETE'
    save('mast-query.csv',[dict(url=url,n=len(out['data']),sha=hashlib.sha256(r.content).hexdigest())])
    rows=[{k:t[k] for k in ['obs_collection','instrument_name','proposal_id','obs_id','filters','dataproduct_type','t_exptime','dataRights']} for t in out['data'] if t['obs_collection'] in ['JWST','HST']]
    if rows: save('mast.csv',rows)

if __name__=='__main__':
    jobs=[t for t in read(cache/'prior-eso-multinight') if t['target_name']=='GS347' and t['obs_collection']=='MUSE']
    with ThreadPoolExecutor(3) as pool:
        task=pool.submit(mast)
        rows=list(pool.map(probe,jobs))
        frames=[p for t in rows for p in t['raw'].split()]
        assert len(set(frames))==len(frames)
        save('muse.csv',rows)
        task.result()
