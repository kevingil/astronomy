from gather import *
import subprocess
import re
def get(id):
    url='https://arxiv.org/pdf/'+id
    r=requests.get(url,timeout=100)
    r.raise_for_status()
    data=subprocess.run(['pdftotext','-layout','-','-'],input=r.content,stdout=subprocess.PIPE,check=True).stdout
    (dest/(id+'.txt')).write_bytes(data)
    print(id,[l.strip()[:190] for l in data.decode().splitlines() if re.search('0603.{0,12}3558|090[.]98|90[.]987|3[.]08[56789]',l,re.I)][:10],flush=True)
    return dict(id=id,url=url,sha=hashlib.sha256(r.content).hexdigest())
if __name__=='__main__':
    with ThreadPoolExecutor(2) as p:save('lens-papers.csv',list(p.map(get,['2408.10320','2601.14422','2503.08041'])))
