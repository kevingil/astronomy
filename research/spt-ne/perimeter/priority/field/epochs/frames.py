from retrieve_vis import *
root='https://irsacloud.ipac.caltech.edu/'
def chunk(url,off,n):
    with requests.get(url,headers={'Range':f'bytes={off}-{off+n-1}'},stream=True,timeout=52) as r:
        assert r.status_code==206 and r.headers['Content-Range'].startswith(f'bytes {off}-{off+n-1}/'),(url,r.status_code,r.headers.get('Content-Range'))
        assert len(r.content)==n
        return r.content
def qs():
    ids=','.join(sorted(set(t for r in read('vis.csv') for t in r['observation_id_list'].split())))
    yield 'visframes',tap(eas,"SELECT TOP 1000 observation_id,file_name,file_path,stc_s,obs_time,creation_date FROM dr1.frame_catalog WHERE instrument_name='VIS' AND observation_id IN ("+ids+")")
    yield 'sample',tap('https://irsa.ipac.caltech.edu/TAP/sync',"SELECT TOP 50 uri,contentLength FROM euclid.artifact_euclid_dr1 WHERE uri LIKE 'ibe/data/euclid/dr1/VIS_CAL_CATALOG/3194/%'")
    yield 'types2',tap(eas,"SELECT TOP 50 product_type,file_path FROM dr1.basic_download_data WHERE file_path LIKE '%/MER/102021016/VIS%'")
if __name__=='__main__':
    with ThreadPoolExecutor(3) as pool:save('frame-queries.csv',list(pool.map(fetch,qs())))
    url=root+next(a['uri'] for a in read('artifacts.csv') if 'CATALOG-PSF' in a['uri'])
    b=chunk(url,0,14400)
    print(fits.Header.fromstring(b[2880:]).tostring(sep='\n',padding=False)[:1050])
    url=root+'ibe/data/euclid/dr1/VIS_CAL_CATALOG/3194/'+next(t['file_name'] for t in read('catalogs.csv') if t['instrument_name']=='VIS')
    b=chunk(url,0,43200)
    h=fits.Header.fromstring(b);print(len(h.tostring()))
    g=fits.Header.fromstring(b[len(h.tostring()):])
    print(g.tostring(sep='\n',padding=False)[:1200])
