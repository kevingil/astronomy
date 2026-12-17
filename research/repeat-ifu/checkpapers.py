from papers import *
import subprocess
extra=['2404.15413','2512.16981','2602.04979','2503.07074','2506.14896','2304.09888']
def fetch_pdf(key):
    url='https://arxiv.org/pdf/'+key
    row=dict(key=key,url=url,sha='',status='',error='')
    try:
        r=requests.get(url,timeout=80)
        row['status']=r.status_code
        r.raise_for_status()
        assert r.content.startswith(b'%PDF')
        row['sha']=hashlib.sha256(r.content).hexdigest()
        subprocess.run(['pdftotext','-layout','-',str(cache/(key+'.txt'))],input=r.content,check=True)
    except Exception as e:row['error']=str(e)[:120]
    print(key,row['status'],row['error'],flush=True)
    return row
if __name__=='__main__':
    with ThreadPoolExecutor(3) as pool:
        save('pdf.csv',list(pool.map(fetch_pdf,extra)))
