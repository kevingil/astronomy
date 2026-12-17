from maps import *
import re,json,html
def invoke(service,**kw):
    return url('https://mast.stsci.edu/api/v0/invoke',request=json.dumps(dict(service=service,params=kw,format='json',pagesize=8,page=1)))
def archive(t):
    k,path=t
    m=dict(key=k,url=path,status='',sha='',err='')
    try:
        r=requests.get(path,timeout=35)
        m.update(status=r.status_code,sha=hashlib.sha256(r.content).hexdigest())
        r.raise_for_status()
        if 'invoke' in path:
            d=r.json()
            print(k,d.get('status'),d.get('paging'),d.get('msg',''),str(d.get('data',[])[:1])[:1300],flush=True)
            if d.get('data'):save('rom-'+k+'.csv',d['data'])
        else:
            h=re.sub(r'<(script|style)\b.*?</\1>',' ',r.text,flags=re.S|re.I)
            h=html.unescape(re.sub(r'\s+',' ',re.sub(r'<[^>]*>',' ',h)))
            print(k,r.url,h[:210],re.findall('.{0,70}(?:launched|liftoff|launch date|first images|first light|open access|available to|data release|commissioning).{0,140}',h,flags=re.I)[:6],flush=True)
            Path('rom-'+k+'.txt').write_text(h[:36000])
    except Exception as e:m['err']=str(e)[:100];print(k,m['err'],flush=True)
    return m
def initial():
    yield 'nasa','https://science.nasa.gov/mission/roman-space-telescope/'
    yield 'blog','https://www.nasa.gov/blogs/roman-space-telescope/'
    yield 'stsci','https://roman.stsci.edu/'
    yield 'mast','https://archive.stsci.edu/missions-and-data/roman'
    yield 'sample',invoke('Mast.Caom.Filtered',columns='*',filters=[dict(paramName='obs_collection',values=['ROMAN'])])
    yield 'program',invoke('Mast.Caom.Filtered',columns='*',filters=[dict(paramName='obs_collection',values=['ROMAN']),dict(paramName='proposal_id',values=['1062','01062'])])
if __name__=='__main__':
    with ThreadPoolExecutor(4) as pool:save('roman-log.csv',list(pool.map(archive,initial())))
