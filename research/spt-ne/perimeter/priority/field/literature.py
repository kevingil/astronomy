"""Scan Euclid morphology, lensing and cluster papers for catalog links and object names."""
from archives import *
import re
def papers():
    items={t['arxiv']:t['title'] for k in ['cl','q1','edf','dawn','quartet'] for t in read('paper-'+k+'.csv') if t['arxiv']}
    for n in ['2503.15310','2609.08962','2503.15309','2503.15328','2606.20829','2506.03836','2503.15313','2408.05275','2503.15324','2503.15330','2611.15891']:
        yield n,items.get(n,'')
def check(item):
    n,title=item
    u='https://arxiv.org/pdf/'+n
    m=dict(arxiv=n,title=title,url=u,status='',sha='',pages='',error='')
    hits=[]
    try:
        r=requests.get(u,timeout=70)
        m.update(status=r.status_code,sha=hashlib.sha256(r.content).hexdigest())
        r.raise_for_status()
        doc=subprocess.run(['pdftotext','-layout','-','-'],input=r.content,capture_output=True,check=True).stdout.decode('utf-8',errors='replace')
        pages=doc.rstrip().split('\f')
        m['pages']=len(pages)
        for i,page in enumerate(pages):
            for j,ln in enumerate(page.splitlines()):
                s=' '.join(ln.split())
                match=re.search(r'0411.{0,9}4819|62\.803\d+|04.?11.?12\.[678]|−?48.?19.?00\.|0\.320[34567]|6280335[0-9]{9,}|116\.28YT|481900\.',s,re.I)
                link=re.search(r'zenodo|data availability|cdsarc|available (?:online|via|at)|huggingface|github\.com|galaxyzoo\.org|datalabs|vizier|zooniverse\.org',s,re.I)
                if match or link:hits.append(dict(arxiv=n,page=i+1,line=j+1,kind='object' if match else 'access',text=s[:245]))
    except Exception as e:m['error']=str(e)[:130]
    print(n,m['status'],m['pages'],len(hits),m['error'],flush=True)
    return m,hits
if __name__=='__main__':
    with ThreadPoolExecutor(2) as pool:results=list(pool.map(check,papers()))
    save('papers.csv',[m for m,_ in results])
    save('paper-text.csv',[t for _,rows in results for t in rows])
