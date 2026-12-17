from priorlight import *
import urllib.parse as up
def units(t):
    u=up.urlsplit(t['url'])
    p=dict(up.parse_qsl(u.query))
    p.update(CIRCLE='62.803176 -48.316786 0.00035',BAND='6.605e-7 6.620e-7')
    url=up.urlunsplit(u._replace(query=up.urlencode(p)))
    meta=dict(j=t['j'],url=url,status='',sha='',unit='',calibration='',provenance='',error='')
    try:
        r=requests.get(url,timeout=45)
        meta.update(status=r.status_code,sha=hashlib.sha256(r.content).hexdigest())
        r.raise_for_status()
        with fits.open(io.BytesIO(r.content)) as hd:
            src=hd[0].header
            h=hd['DATA'].header
            meta.update(unit=h.get('BUNIT',''),calibration=h.get('CTYPE3',''),provenance=' '.join(src[k] for k in src if k.startswith('PROV'))==t['raw'])
    except Exception as e:meta.update(error=str(e)[:130])
    print(meta['j'],meta['status'],meta['unit'],meta['calibration'],meta['error'],flush=True)
    return meta
if __name__=='__main__':
    with ThreadPoolExecutor(2) as pool:save('units.csv',list(pool.map(units,[t for t in read('../discover.csv')+read('../validate.csv') if t['start']=='6600'])))
