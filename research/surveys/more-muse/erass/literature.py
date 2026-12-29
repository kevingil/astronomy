from gather import *
import subprocess
def paper():
    url='https://arxiv.org/pdf/2304.02499'
    r=requests.get(url,timeout=85)
    r.raise_for_status()
    text=subprocess.run(['pdftotext','-layout','-','-'],input=r.content,stdout=subprocess.PIPE,check=True).stdout
    (dest/'discovery.txt').write_bytes(text)
    save('paper.csv',[dict(url=url,sha=hashlib.sha256(r.content).hexdigest())])
if __name__=='__main__':paper()
