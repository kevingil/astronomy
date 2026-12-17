from prepare import *
import subprocess
def paper(ref):
    url='https://arxiv.org/pdf/'+ref
    r=requests.get(url,timeout=110)
    r.raise_for_status()
    subprocess.run(['pdftotext','-layout','-',str(dest/(ref+'.txt'))],input=r.content,check=True)
    return dict(ref=ref,url=url,sha=hashlib.sha256(r.content).hexdigest())
if __name__=='__main__':
    with ThreadPoolExecutor(2) as p:save('papers.csv',list(p.map(paper,['2505.09542','2410.01874'])))
