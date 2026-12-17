from literature import *
import re
def get(id):
    url='https://arxiv.org/pdf/'+id
    r=requests.get(url,timeout=100)
    r.raise_for_status()
    data=subprocess.run(['pdftotext','-layout','-','-'],input=r.content,stdout=subprocess.PIPE,check=True).stdout
    (dest/(id+'.txt')).write_bytes(data)
    print(id,[l.strip()[:190] for l in data.decode().splitlines() if re.search('0501.{0,16}0733|050129|75[.]372[578]|eRASS1 J05',l,re.I)][:10],flush=True)
    return dict(id=id,url=url,sha=hashlib.sha256(r.content).hexdigest())
if __name__=='__main__':
    with ThreadPoolExecutor(2) as p:save('later.csv',list(p.map(get,['2612.02659','2603.12810','2310.13466'])))
