"""Targeted archive coverage and searches for dedicated field catalogs."""
import sys
from pathlib import Path
sys.path[:0]=['..','../../..']
from survey import *
def queries():
    pos=f"POINT('ICRS',{ra:.7f},{dec:.7f})"
    area=f"1=CONTAINS({pos},s_region)"
    sky='https://sky.esa.int/esasky-tap/tap/sync'
    eas='https://eas.esac.esa.int/tap-server/tap/sync'
    yield 'eas',tap(eas,'SELECT TOP 3000 table_name FROM TAP_SCHEMA.tables')
    yield 'sky',tap(sky,f"SELECT TOP 300 obs_id,instrument_name,dataproduct_type,em_min,em_max FROM ivoa.obscore WHERE {area}")
    yield 'cadc',tap('https://ws.cadc-ccda.hia-iha.nrc-cnrc.gc.ca/argus/sync',f"SELECT TOP 500 o.collection,o.proposal_id,o.instrument_name,p.productID,p.dataProductType FROM caom2.Plane p JOIN caom2.Observation o ON p.obsID=o.obsID WHERE o.collection IN ('HST','JWST','CFHT','HSC','UKIRT') AND 1=CONTAINS({pos},p.position_bounds)")
    yield 'alma',tap('https://almascience.eso.org/tap/sync',f"SELECT TOP 100 proposal_id,target_name,member_ous_uid,frequency_support FROM ivoa.obscore WHERE {area}")
    yield 'mast',make('https://mast.stsci.edu/api/v0.1/Mashup/Mast.Caom.Cone',ra=ra,dec=dec,radius=.001,format='json')
    yield 'eso',tap('https://archive.eso.org/tap_obs/sync',f"SELECT TOP 250 obs_id,target_name,instrument_name,dataproduct_type,em_min,em_max FROM ivoa.ObsCore WHERE {area}")
    for k,q in [('edf','fulltext "EDF-S" AND (title catalog OR title catalogue OR title photometry OR title survey)'),('muse','fulltext "116.28YT" OR fulltext "116.28YT.001"'),('q1','title Euclid AND (title morphology OR title classification OR title "galaxy zoo" OR title "deblending")'),('dawn','title "Cosmic Dawn Survey" OR title "Euclid Deep Field South"'),('cl','fulltext "J0411.2-4819"'),('quartet','fulltext "J0411-4819" AND date > 2024'),('spt','fulltext "SPT0411" OR fulltext "SPT-0411" OR fulltext "SPTCLJ0411"')]:
        yield 'paper-'+k,make('https://inspirehep.net/api/literature',q=q,fields='titles,arxiv_eprints,dois',size=200)
def fetch(t):
    k,url=t
    m=dict(key=k,url=url,status='',sha='',n='',error='')
    try:
        r=requests.get(url,timeout=45)
        m.update(status=r.status_code,sha=hashlib.sha256(r.content).hexdigest())
        r.raise_for_status()
        if k.startswith('paper-'):
            hits=r.json()['hits']
            data=[]
            for p in hits['hits']:
                u=p['metadata']
                data.append(dict(id=p['id'],title=u['titles'][0]['title'],arxiv=next((t['value'] for t in u.get('arxiv_eprints',[])),''),doi=next((t['value'] for t in u.get('dois',[])),'')))
            assert len(data)==hits['total']
        elif k=='mast':
            data=[{i:b.get(i,'') for i in ['obs_id','obs_collection','instrument_name','proposal_id']} for b in r.json()['data']]
        else:
            assert not r.text.lstrip().startswith('<'),r.text[-160:]
            data=list(csv.DictReader(io.StringIO(r.text)))
        m['n']=len(data)
        if data:save(k+'.csv',data)
    except Exception as e:m['error']=str(e)[:140] or 'invalid response'
    print(k,m['status'],m['n'],m['error'][:55],flush=True)
    return m
if __name__=='__main__':
    with ThreadPoolExecutor(3) as pool:save('archives.csv',list(pool.map(fetch,queries())))
