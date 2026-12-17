from archives import *
import numpy as np
def run():
    meta=next(t for t in read('zen-15002907.csv') if t['name']=='morphology_catalogue.csv')
    u=meta['download']
    m=hashlib.md5()
    sha=hashlib.sha256()
    n=0
    total=0
    match=[]
    q=read('merq1.csv')[0]
    with requests.get(u,timeout=115,stream=True) as r:
        print(r.status_code,r.headers.get('Content-Length'),flush=True)
        r.raise_for_status()
        def chunks():
            nonlocal total
            for data in r.iter_content(2**20):
                m.update(data)
                sha.update(data)
                total+=len(data)
                if total//(2**20)%100==0:print(total,flush=True)
                yield data
        def stream():
            tail=b''
            for data in chunks():
                a=(tail+data).split(b'\n')
                tail=a.pop()
                for s in a:yield s.decode('utf-8')
            if tail:yield tail.decode('utf-8')
        reader=csv.reader(stream())
        names=next(reader)
        print(names[:25],flush=True)
        j=names.index('tile_index')
        i=names.index('object_id')
        for line in reader:
            if not line:continue
            assert len(line)==len(names)
            n+=1
            if line[j]=='102021016' or line[i]==q['object_id']:
                match.append(dict(zip(names,line)))
    print(n,len(match),total,m.hexdigest(),flush=True)
    assert total==int(meta['size']) and 'md5:'+m.hexdigest()==meta['checksum']
    save('zoo-meta.csv',[dict(url=u,sha=sha.hexdigest(),bytes=total,md5=m.hexdigest(),rows=n,local=len(match))])
    if match:
        from morphology import project
        save('zoo-tile.csv',project(match))
        print([t['object_id'] for t in match if t['object_id']==q['object_id']])
if __name__=='__main__':run()
