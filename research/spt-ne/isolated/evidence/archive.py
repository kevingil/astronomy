import sys,io,csv
sys.path[:0]=['../..','..']
from prior import *
from pathlib import Path
from astropy.coordinates import SkyCoord
from astropy.io import fits
from astropy.wcs import WCS
import numpy as np
ra,dec=62.8170103,-48.3168455
def queries():
    area=f"1=CONTAINS(POINT('ICRS',{ra},{dec}),s_region)"
    yield 'eso',tap('https://archive.eso.org/tap_obs/sync',f"SELECT TOP 500 obs_id,proposal_id,target_name,dataproduct_type,instrument_name,em_min,em_max,t_exptime,s_ra,s_dec FROM ivoa.ObsCore WHERE {area} AND dataproduct_type IN ('spectrum','cube')")
    yield 'hst',tap('https://hst.esac.esa.int/tap-server/tap/sync',f'SELECT TOP 100 obs_id,instrument_name,dataproduct_type FROM ivoa.obscore WHERE {area}')
    yield 'mast',make('https://mast.stsci.edu/api/v0.1/Mashup/Mast.Caom.Cone',ra=ra,dec=dec,radius=.0015,format='json')
    yield 'gemini',f'https://archive.gemini.edu/jsonsummary/sr=250/ra={ra}/dec={dec}/spectroscopy/'
    yield 'simbad',tap('https://simbad.cfa.harvard.edu/simbad/sim-tap/sync',f"SELECT TOP 200 main_id,ra,dec,rvz_redshift,rvz_bibcode FROM basic WHERE 1=CONTAINS(POINT('ICRS',ra,dec),CIRCLE('ICRS',{ra},{dec},0.006))")
    yield 'ned',make('https://ned.ipac.caltech.edu/cgi-bin/objsearch',search_type='Near Position Search',in_csys='Equatorial',in_equinox='J2000.0',lon=str(ra)+'d',lat=str(dec)+'d',radius=.36,of='xml_main')
def pull(job):
    k,u=job
    m=dict(k=k,url=u,status='',sha='',n='',err='')
    try:
        r=requests.get(u,timeout=40)
        m.update(status=r.status_code,sha=hashlib.sha256(r.content).hexdigest())
        r.raise_for_status()
        if k=='gemini':
            keys='name program_id observation_id instrument object ra dec ut_datetime exposure_time filter_name disperser focal_plane_mask observation_class detector_binning qa_state data_md5'.split()
            rows=[{c:t.get(c) for c in keys} for t in r.json()]
        elif k=='mast':
            rows=[{c:t.get(c) for c in ['obsid','obs_collection','instrument_name','proposal_id','obs_id','s_ra','s_dec']} for t in r.json()['data']]
        elif k=='ned':
            from astropy.io.votable import parse
            tab=next(t for t in parse(io.BytesIO(r.content)).iter_tables() if t.array is not None and len(t.array))
            rows=[dict(main_id=t[1],ra=t[2],dec=t[3],rvz_redshift=t[6]) for t in tab.array]
        else:
            assert not r.text.strip().startswith('<'),r.text[-150:]
            rows=list(csv.DictReader(io.StringIO(r.text)))
        if k in ('simbad','ned'):
            for t in rows:t['sep']=SkyCoord(float(t['ra']),float(t['dec']),unit='deg').separation(SkyCoord(ra,dec,unit='deg')).arcsec
            rows.sort(key=lambda t:t['sep'])
        if rows:save(k+'.csv',rows)
        m['n']=len(rows)
    except Exception as e:m['err']=repr(e)[:185]
    print(k,m['n'],m['err'][:88],flush=True)
    return m
if __name__=='__main__':
    with ThreadPoolExecutor(3) as pool:save('requests.csv',list(pool.map(pull,queries())))
