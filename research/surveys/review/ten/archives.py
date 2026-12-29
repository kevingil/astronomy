"""Summarize the ten archive responses. Reject failures and unexpected headers."""
from xcheck import *
from astropy.time import Time

def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()

def run():
    audits=[]; summaries=[]; shutters=[]
    for i,k in enumerate(keys):
        a,b=positions[k]
        p=TEMP/f'mast{i}'
        data=json.loads(p.read_text())
        assert data['status']=='COMPLETE' and len(data['data'])<10000
        audits.append(dict(name=k,query='MAST',rows=len(data['data']),nearest_arcsec='',sha256=sha(p)))
        for t in data['data']:
            if t['obs_collection'] not in ['JWST','HST','HLSP'] or t['dataproduct_type']=='image':continue
            if t['obs_collection']=='HLSP' and 'G141' not in str(t['filters']):continue
            release=t['t_obs_release']
            summaries.append(dict(name=k,id=t['obs_id'],instrument=t['instrument_name'],filters=t['filters'],access=t['dataRights'],
                release_UTC=Time(release,format='mjd').iso[:16] if release else '',products=len(json.loads((TEMP/('prod'+str(t['obsid']))).read_text())['data']) if (TEMP/('prod'+str(t['obsid']))).exists() else ''))
        for query,cols in [('fiber','mean_fiber_ra,mean_fiber_dec,z,zwarn'),('sdss','ra,dec,z'),('eso','obs_id,obs_collection')]+([] if i in xids else [('euwide','object_id,ra,dec'),('eudeep','object_id,ra,dec'),('raw','instrument,prog_id')]):
            p=TEMP/(query+str(i))
            assert p.read_text().startswith(cols)
            rows=read(p)
            ds=[]
            for row in rows:
                if query in ('raw','sdss','fiber','euwide','eudeep'):
                    x=float(row.get('ra',row.get('mean_fiber_ra')))
                    y=float(row.get('dec',row.get('mean_fiber_dec')))
                    ds.append(3600*np.hypot((x-a)*np.cos(np.deg2rad(b)),y-b))
            audits.append(dict(name=k,query=query,rows=len(rows),nearest_arcsec=round(min(ds),4) if ds else '',sha256=sha(p)))
        if i in [1,2]:
            for p in sorted(TEMP.glob('jw06368*msa.fits')):
                with fits.open(p) as f:
                    t=f['SHUTTER_INFO'].data
                    s=f['SOURCE_INFO'].data
                    s=s[np.isin(s['source_id'],t['source_id'])]
                    d=np.hypot((s['ra']-a)*np.cos(np.deg2rad(b)),s['dec']-b)*3600
                    shutters.append(dict(name=k,metadata=p.name,source=s['source_id'][np.argmin(d)],arcsec=round(min(d),4),sha256=sha(p)))
    write('archives',audits)
    write('spectroscopy',summaries)
    write('shutters',shutters)
if __name__=='__main__':run()
