from prior95 import *
import subprocess
def pull(key):
    url='https://arxiv.org/pdf/'+key
    r=requests.get(url,timeout=90)
    row=dict(key=key,url=url,status=r.status_code,sha=hashlib.sha256(r.content).hexdigest(),bytes=len(r.content))
    if r.content.startswith(b'%PDF'):
        text=subprocess.run(['pdftotext','-layout','-','-'],input=r.content,stdout=subprocess.PIPE,check=True).stdout
        (cache/('C95-'+key+'.txt')).write_bytes(text)
    print(row,flush=True)
    return row
if __name__=='__main__':
    with ThreadPoolExecutor(2) as p:save('papers.csv',list(p.map(pull,['2611.15891','2503.19196','2110.02418','2612.00329'])))
