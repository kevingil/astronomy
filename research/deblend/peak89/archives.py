"""Independent instrument coverage at the position of SPT NE 89."""
from catalogue import *
from prior import tap
def links():
    obs="1=CONTAINS(POINT('ICRS',"+str(a)+","+str(b)+"),s_region)"
    def near(x,y,rad):
        return f"1=CONTAINS(POINT('ICRS',{x},{y}),CIRCLE('ICRS',{a},{b},{rad}))"
    esa='https://sky.esa.int/esasky-tap/tap/sync'
    eso='https://archive.eso.org/tap_obs/sync'
    yield 'jwst',tap(esa,f"SELECT TOP 200 obs_id,instrument_name,dataproduct_type,s_ra,s_dec FROM observations.mv_v_jwst_obs_fdw WHERE {near('s_ra','s_dec',0.15)}")
    yield 'hst',tap('https://hst.esac.esa.int/tap-server/tap/sync',f"SELECT TOP 200 obs_id,instrument_name,dataproduct_type,s_ra,s_dec FROM ivoa.obscore WHERE {obs}")
    yield 'eso',tap(eso,f"SELECT TOP 300 obs_id,target_name,instrument_name,dataproduct_type,em_min,em_max,proposal_id FROM ivoa.ObsCore WHERE {obs} AND dataproduct_type IN ('spectrum','cube')")
    yield 'alma',tap('https://almascience.eso.org/tap/sync',f"SELECT TOP 150 proposal_id,target_name,member_ous_uid,frequency_support FROM ivoa.obscore WHERE {obs} AND dataproduct_type='cube'")
    yield 'cadc',tap('https://ws.cadc-ccda.hia-iha.nrc-cnrc.gc.ca/argus/sync',f"SELECT TOP 200 o.collection,o.proposal_id,o.instrument_name,p.productID,p.dataProductType FROM caom2.Plane p JOIN caom2.Observation o ON p.obsID=o.obsID WHERE 1=CONTAINS(POINT('ICRS',{a},{b}),p.position_bounds) AND p.dataProductType IN ('spectrum','cube')")
    yield 'esoraw',tap(eso,f"SELECT TOP 200 instrument,prog_id,object,ins_mode,dp_id FROM dbo.raw WHERE {near('ra','dec',0.035)} AND dp_cat='SCIENCE'")
    yield 'gemini',f"https://archive.gemini.edu/jsonsummary/sr=120/ra={a}/dec={b}/spectroscopy/"
    yield 'hst2',tap(esa,f"SELECT TOP 200 * FROM observations.mv_v_hst_obs_fdw WHERE {near('s_ra','s_dec',0.08)}")
def fetch(t):
    key,url=t
    out=dict(source=key,url=url,status='',sha='',n='',error='')
    try:
        r=requests.get(url,timeout=55)
        out.update(status=r.status_code,sha=hashlib.sha256(r.content).hexdigest())
        r.raise_for_status()
        if key=='gemini':
            rows=r.json()
            assert isinstance(rows,list)
        else:
            assert not r.text.lstrip().startswith('<'),r.text[-175:]
            assert ',' in r.text.splitlines()[0]
            rows=list(csv.DictReader(io.StringIO(r.text)))
        if rows:save('archive-'+key+'.csv',rows)
        out['n']=len(rows)
    except Exception as e:out['error']=str(e)[:175] or 'unexpected response'
    print(key,out['status'],out['n'],out['error'],flush=True)
    return out
if __name__=='__main__':
    with ThreadPoolExecutor(3) as pool:save('archives.csv',list(pool.map(fetch,links())))
