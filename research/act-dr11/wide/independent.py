from pathlib import Path
import hashlib
import extract,scan
from frame import *
def replay(jk):
    j,k=jk
    results=[]
    # Both analysis paths consume exactly the same freshly retrieved science array.
    for attempt in range(3):
        try:
            w,a,c,m=get(j,scan.predict(k).mean(),22)
            break
        except Exception:
            if attempt==2:raise
    return w,a,c,m
def run():
    import threading
    buf=threading.local()
    def shared(j,l,width=22):
        w,a,c,m=buf.data
        assert m['j']==j and abs(m['lam']-l)<1.e-8
        return w,a,c,dict(m)
    scan.get=extract.get=shared
    refs=np.load('stamps.npz')
    def compare(jk):
        j,k=jk
        buf.data=replay(jk)
        _,a,_,m=buf.data
        h=hashlib.sha256(a.tobytes()).hexdigest()
        _,maps=scan.plane(jk)
        _,data=extract.extract(jk)
        for key,value in data.items():
            assert np.allclose(value,refs[key],equal_nan=True,atol=1.e-6,rtol=1.e-6),key
        del buf.data
        return dict(j=j,k=k,sha=m['sha'],science=h,n=len(data)),maps
    jobs=[(j,k) for k in scan.lines for j in range(5)]
    pool=ThreadPoolExecutor(3)
    results=list(pool.map(compare,jobs))
    pool.shutdown()
    logs=[m for m,b in results]
    save('independent.csv',logs)
    for group,J in [('early',[0]),('late',[1,2,3,4])]:
        tables={k:scan.stack([b for m,b in results if m['k']==k and m['j'] in J]) for k in scan.lines}
        rows=read(group+'.csv')
        if group=='early':
            q=sum([scan.select(k,tables[k]) for k in scan.which],[])
            assert len(q)==len(rows) and all(all(str(v)==t[k] for k,v in r.items()) for r,t in zip(q,rows))
        for r in rows:
            for k in tables:
                assert np.isclose(float(r[k]),int(r['sign'])*tables[k][scan.coordinates(r)],atol=.00006,equal_nan=True)
        print(group,'verified',len(rows),flush=True)
    Path('repeated.sha256').write_text(''.join(scan.sha(p)+'  '+p+'\n' for p in ['independent.py','independent.csv','early.csv','late.csv','stamps.npz']))
if __name__=='__main__':run()
