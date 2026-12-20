from single import ra,dec
from prepare import *
import literature
def jobs():
    for i,q in enumerate(['title EIGER and (title galaxies or title galaxy)','fulltext "J0100+2802" and (title Lyman or title emitters)','fulltext "J0100+2802" and (fulltext "5.104" or fulltext "5.105" or fulltext "5.106")','fulltext "J0100+2802" and fulltext "grism" and fulltext "catalog"']):
        yield 'inspire-j'+str(i),make('https://inspirehep.net/api/literature',q=q,fields='titles,arxiv_eprints,dois',size=110)
    yield 'vizier',make('https://vizier.cds.unistra.fr/viz-bin/asu-tsv',**{'-c':f'{ra} +{dec}','-c.rs':'2','-out.max':100,'-out.add':'_r'})
    yield 'zenodo',make('https://zenodo.org/api/records',q='title:EIGER AND (title:galaxies OR title:JWST)',size=12)
def mast():
    key=f'{ra}, {dec}, 0.0004'
    req=dict(service='Mast.Caom.Cone',params=dict(ra=float(ra),dec=float(dec),radius=.0004),format='json',pagesize=5000,page=1)
    url=make('https://mast.stsci.edu/api/v0/invoke',request=json.dumps(req))
    r=requests.get(url,timeout=110)
    r.raise_for_status()
    data=r.json()
    assert data['status']=='COMPLETE'
    save('point-query.csv',[dict(url=url,sha=hashlib.sha256(r.content).hexdigest(),n=len(data['data']))])
    rows=[{k:t[k] for k in ['obsid','obs_collection','instrument_name','proposal_id','obs_id','filters','dataproduct_type','t_exptime','dataRights']} for t in data['data'] if t['obs_collection'] in ('JWST','HST')]
    if rows:save('point.csv',rows)
if __name__=='__main__':
    with ThreadPoolExecutor(3) as pool:
        task=pool.submit(mast)
        res=list(pool.map(literature.get,jobs()))
        save('ancillary.csv',[r for r,_ in res])
        papers=[t for _,lst in res for t in lst]
        if papers:save('more-papers.csv',papers)
        task.result()
