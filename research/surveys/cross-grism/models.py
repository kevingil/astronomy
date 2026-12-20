from inputs import *
def refs(name):
    params={r['ref']:r for r in read(name+'-inputs.csv')}
    selected={t['productFilename']:t for t in read(name+'-products.csv')}
    rows=[]
    for model,t in params.items():
        rec=selected[t['name']]
        raw,r=part(rec,int(rec['size'])-172032,172032)
        if raw.count(b'\xd3BLK')<10:
            with requests.get(r['url'],headers={'Range':'bytes=0-2879'},timeout=70,stream=True) as response:
                assert response.status_code==206
                size=int(response.headers['Content-Range'].split('/')[-1])
            raw,r=part(rec,size-172032,172032)
        assert raw.count(b'\xd3BLK')>=10
        assert b'#ASDF' in raw and b'nircam_grism_dispersion' in raw
        rows.append(dict(**r,ref=model,grism=t['grism'],module=t['module'],band=t['band']))
    save(name+'-models.csv',rows)
if __name__=='__main__':
    with ThreadPoolExecutor(3) as p:list(p.map(refs,sys.argv[1:]))
