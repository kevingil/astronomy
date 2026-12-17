from survey import *
def jobs():
    yield 'gemini',f'https://archive.gemini.edu/jsonsummary/sr=175/ra={ra}/dec={dec}/imaging/'
    obs='https://archive.eso.org/tap_obs/sync'
    target=f"1=CONTAINS(POINT('ICRS',{ra},{dec}),s_region)"
    yield 'spectroscopy',tap(obs,f"SELECT TOP 300 obs_id,target_name,proposal_id,instrument_name,dataproduct_type,t_min,t_max FROM ivoa.ObsCore WHERE {target} AND dataproduct_type IN ('spectrum','cube')")
    yield 'eso-images',tap(obs,f"SELECT TOP 300 obs_id,target_name,proposal_id,instrument_name,dataproduct_type,t_min,t_max,em_min,em_max FROM ivoa.ObsCore WHERE {target} AND dataproduct_type='image'")
    yield 'hst',tap('https://hst.esac.esa.int/tap-server/tap/sync',f'SELECT TOP 100 obs_id, instrument_name, dataproduct_type FROM ivoa.obscore WHERE {target}')
    irsa='https://irsa.ipac.caltech.edu/TAP/sync'
    for k in ['mer_morphology','phz_photo_z','mer_catalogue']:
        yield 'q1-'+k,tap(irsa,f'SELECT TOP 10 * FROM euclid_q1_{k} WHERE object_id=-628033586483169389')
    for k in ['deep_mode','wide_mode']:
        yield k,tap(irsa,f"SELECT TOP 30 object_id,ra,dec FROM euclid_dr1_mer_catalogue_{k} WHERE 1=CONTAINS(POINT('ICRS',ra,dec),CIRCLE('ICRS',{ra},{dec},0.002))")
    yield 'z-matches',tap('https://simbad.cfa.harvard.edu/simbad/sim-tap/sync',f"SELECT TOP 500 main_id,ra,dec,rvz_redshift FROM basic WHERE 1=CONTAINS(POINT('ICRS',ra,dec),CIRCLE('ICRS',{ra},{dec},0.02))")
def inspect(t):
    k,url=t
    m=dict(key=k,url=url,status='',sha='',rows='',error='')
    try:
        r=requests.get(url,timeout=50)
        m.update(status=r.status_code,sha=hashlib.sha256(r.content).hexdigest())
        r.raise_for_status()
        if k=='gemini':
            rows=[{k:t.get(k,'') for k in 'name program_id observation_id instrument object ra dec ut_datetime exposure_time filter_name disperser focal_plane_mask observation_class detector_binning qa_state data_md5'.split()} for t in r.json()]
        else:
            assert not r.text.startswith('<') and ',' in r.text[:130],r.text[-165:]
            rows=list(csv.DictReader(io.StringIO(r.text)))
        m['rows']=len(rows)
        if rows:
            if 'ra' in rows[0]:
                for t in rows:t['sep']=sep(t['ra'],t['dec'])
                rows.sort(key=lambda t:t['sep'])
            save('img-'+k+'.csv',rows)
    except Exception as e:m['error']=str(e)[:155] or 'unexpected format'
    print(k,m['status'],m['rows'],m['error'][:60],flush=True)
    return m
if __name__=='__main__':
    with ThreadPoolExecutor(3) as pool:save('imaging.csv',list(pool.map(inspect,jobs())))
