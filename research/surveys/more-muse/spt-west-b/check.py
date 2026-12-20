"""Audit SPT west history and predictions without a network connection."""
from pathlib import Path
import hashlib,csv
from collections import Counter
root=Path(__file__).resolve().parent
def read(name):
    with (root/(name+'.csv')).open() as f:return list(csv.DictReader(f))
if __name__=='__main__':
    for line in (root/'freeze.sha256').read_text().splitlines():
        h,n=line.split('  ',1)
        assert hashlib.sha256((root/n).read_bytes()).hexdigest()==h,n
    m=read('muse')
    raw=[t for r in m for t in r['raw'].split()]
    assert len(set(raw))==len(raw)==12
    assert not set(raw).intersection(t for r in read('../spt-west/muse') for t in r['raw'].split())
    dates=set()
    for stage,name,ids in [('early','discover',[0,1,2]),('late','validate',[3,4,5])]:
        rows=read(name)
        assert set(int(t['j']) for t in rows)==set(ids)
        previous=dates.copy()
        for i in ids:
            selected=[r for r in rows if int(r['j'])==i]
            assert all(r['raw']==m[i]['raw'] and r['block']==m[i]['obs_id'] for r in selected)
            assert sorted(int(r['start']) for r in selected)==list(range(4800,9300,750))
            day=int(float(m[i]['t_min']))
            assert day not in previous
            dates.add(day)
        assert min(float(t['correlation']) for t in read(stage+'-offsets'))>.45
    assert len(dates)==2
    for key,dst in [('trials','tests'),('blue','blue-results'),('uv','uv-results'),('carbon','carbon-results')]:
        t,out=read(key),read(dst)
        assert len(t)==len(out) and all(a.items()<=b.items() for a,b in zip(t,out))
        print('SPT west B',key,len(out),Counter((r['sign'],r['repeat']) for r in out))
    cross=read('cross')
    assert len(cross)==24
    pos=[t for t in cross if t['repeat']==t['sign']=='1']
    assert len(pos)==5 and len(set((t['ra'],t['dec']) for t in pos))==3
    assert {t['label'] for t in pos if t['search']=='carbon'}=={'332'}
    late=[t for t in read('fitted') if t['stage']=='late']
    assert len(late)==15 and all(float(t['nearest'])<.20 for t in late)
    assert all(t['boundary']==t['edge']=='0' for t in late)
    assert len(read('space'))==1286 and len(read('webb-images'))==2
