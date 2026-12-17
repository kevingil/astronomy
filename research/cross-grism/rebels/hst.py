from shape import *
from concurrent.futures import ThreadPoolExecutor
def fetch(job):
    t,kind=job
    name=t['obs_id']+'_'+kind+'-cat.ecsv'
    url='https://mast.stsci.edu/api/v0.1/Download/file?uri=mast:HST/product/'+name
    row=dict(name=name,url=url,status='',sha='',nearest='',label='',error='')
    try:
        r=requests.get(url,timeout=65)
        row.update(status=r.status_code,sha=hashlib.sha256(r.content).hexdigest())
        r.raise_for_status()
        d=Table.read(io.BytesIO(r.content),format='ascii.ecsv')
        c=SkyCoord(np.asarray(d['RA']),np.asarray(d['DEC']),unit='deg')
        q=table('trials.csv')[3]
        sep=c.separation(SkyCoord(float(q['ra']),float(q['dec']),unit='deg')).arcsec
        row.update(nearest=np.min(sep),label=d['ID'][np.argmin(sep)])
    except Exception as e:row['error']=str(e)[:130]
    return row
if __name__=='__main__':
    jobs=[(t,k) for t in table('pair.csv') if t['filters']=='detection' for k in ['segment','point']]
    with ThreadPoolExecutor(3) as pool:store('hst.csv',list(pool.map(fetch,jobs)))
