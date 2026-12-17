from recognition import *
import subprocess,re
def inspect(t):
    key=t['arxiv']
    url='https://arxiv.org/pdf/'+key
    meta=dict(arxiv=key,url=url,status='',sha='',n='',error='')
    hits=[]
    try:
        r=requests.get(url,timeout=70)
        meta.update(status=r.status_code,sha=hashlib.sha256(r.content).hexdigest())
        r.raise_for_status()
        assert r.content[:4]==b'%PDF'
        txt=subprocess.run(['pdftotext','-layout','-','-'],input=r.content,capture_output=True,check=True).stdout.decode('utf8',errors='replace')
        for i,page in enumerate(txt.split('\f')):
            for line in page.splitlines():
                if re.search(r'(?:0411.{0,8}4819|62\.803\d*|04.?11.?12\.[678]|48.?19.?00\.|0\.320[34567])',line):
                    hits.append(dict(arxiv=key,page=i+1,match=' '.join(line.split())[:220]))
        meta['n']=len(hits)
    except Exception as e:meta['error']=str(e)[:110] or 'no PDF'
    print(key,meta['status'],meta['n'],meta['error'],flush=True)
    return meta,hits
if __name__=='__main__':
    q={t['arxiv']:t for tag in ['redshift','object','positive'] for t in read('prior-'+tag+'.csv') if t['arxiv']}
    q.update({k:dict(arxiv=k) for k in ['2503.15330','1609.04439']})
    with ThreadPoolExecutor(2) as pool:out=list(pool.map(inspect,q.values()))
    save('articles.csv',[t for t,_ in out])
    save('matches.csv',[r for _,h in out for r in h])
