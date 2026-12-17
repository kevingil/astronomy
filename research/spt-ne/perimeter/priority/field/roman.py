from archives import *
from html import unescape
import re
def lookup(t):
    url='https://archive.stsci.edu/doi/resolve/resolve.html?doi='+t['doi']
    m=dict(doi=t['doi'],title=t['title'],url=url,status='',sha='',data='',link='',error='')
    try:
        r=requests.get(url,timeout=30)
        m.update(status=r.status_code,sha=hashlib.sha256(r.content).hexdigest())
        r.raise_for_status()
        body=r.text.split('Display Data:</div>')[1].split('id="doi-footer"')[0]
        m.update(data=' '.join(unescape(re.sub('<[^>]+>',' ',body)).split())[:700],link=' '.join(re.findall(r'href="([^"]+)"',body))[:350])
    except Exception as e:m['error']=str(e)[:110]
    print(m['doi'],m['data'][:170],m['link'][:100],m['error'],flush=True)
    return m
if __name__=='__main__':save('roman.csv',[lookup(t) for t in read('releases.csv') if t['doi'].startswith('10.17909/')])
