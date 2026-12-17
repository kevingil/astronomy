from zen import *
def retrieve(key,name):
    t=next(t for t in read(f'zen-{key}.csv') if t['name']==name)
    r=requests.get(t['download'],timeout=115)
    r.raise_for_status()
    assert 'md5:'+hashlib.md5(r.content).hexdigest()==t['checksum'] and len(r.content)==int(t['size'])
    return r.content
def item(k):
    rows=index(k)
    print(k,[(t['name'],t['size']) for t in rows][:12],flush=True)
if __name__=='__main__':
    with ThreadPoolExecutor(3) as pool:
        for k in pool.map(item,[19654904,25301188,23681178]):pass
    print(retrieve(17087034,'README.md').decode()[:1960])
    for key,n in [(17087034,'Q1_merger_classification.csv'),(19260200,'lens_table.csv')]:
        d=retrieve(key,n)
        print(d[:450],flush=True)
        print([x[:380] for x in d.splitlines() if b'628033586483169389' in x][:3])
