from archive import *
import json
def more():
    req=dict(service='Mast.Caom.Cone',params=dict(ra=ra,dec=dec,radius=0.0025),format='json',pagesize=1500,page=1)
    m=make('https://mast.stsci.edu/api/v0/invoke',request=json.dumps(req))
    yield 'cone',m
    for k in ('GS2012BQ059*','GS2012BQ059-16*','mask','masks'):
        yield k,'https://archive.gemini.edu/jsonfilelist/'+(k if k.startswith('GS') else 'GS-2012B-Q-59/'+k)+'/'
def check_url(job):
    k,url=job
    o=dict(query=k,url=url,status='',sha='',result='')
    try:
        r=requests.get(url,timeout=35)
        o.update(status=r.status_code,sha=hashlib.sha256(r.content).hexdigest())
        r.raise_for_status()
        z=r.json()
        if k=='cone':
            o.update(result=str(z.get('status'))+' '+str(len(z.get('data',[])))+' '+str(z.get('msg',''))[:80])
            if z.get('data'):
                save('cone.csv',[{j:t.get(j) for j in 'obsid obs_collection target_name instrument_name s_ra s_dec'.split()} for t in z['data']])
        else:
            o.update(result=str(len(z))+' '+str(z)[:70]+' '+str([v for v in z if '059-16' in str(v)])[:140])
    except Exception as e:o.update(result=str(e)[:115])
    print(k,o['status'],o['result'],flush=True)
    return o
if __name__=='__main__':
    with ThreadPoolExecutor(3) as pool:save('additional.csv',list(pool.map(check_url,more())))
