from lookup import *
import subprocess
if __name__=='__main__':
    url='https://zenodo.org/api/records/18804909'
    r=requests.get(url,timeout=55)
    r.raise_for_status()
    rows=[dict(url=url,name='record',sha=hashlib.sha256(r.content).hexdigest())]
    for t in r.json()['files']:
        print(t['key'],t['size'],flush=True)
        if t['key'].lower().endswith('.pdf') and t['size']<100000000:
            link=t['links']['self']
            res=requests.get(link,timeout=90)
            res.raise_for_status()
            assert hashlib.md5(res.content).hexdigest()==t['checksum'].split(':')[-1]
            rows.append(dict(url=link,name=t['key'],sha=hashlib.sha256(res.content).hexdigest()))
            (dest/'talk.pdf').write_bytes(res.content)
            subprocess.run(['pdftotext','-layout',str(dest/'talk.pdf'),str(dest/'talk.txt')],check=True)
    save('talk.csv',rows)
