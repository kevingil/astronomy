"""Verify the selected science products against the exposure split and signed results."""
from pathlib import Path
import hashlib,csv
from collections import Counter
root=Path(__file__).resolve().parent
def read(name):
    with (root/name).open() as f:return list(csv.DictReader(f))
if __name__=='__main__':
    for line in (root/'freeze.sha256').read_text().splitlines():
        h,n=line.split('  ',1)
        assert hashlib.sha256((root/n).read_bytes()).hexdigest()==h,n
    m=read('muse.csv')
    allframes=[t for r in m for t in r['raw'].split()]
    assert len(set(allframes))==len(allframes)==28
    assert not set(allframes).intersection(t for r in read('../south/muse.csv') for t in r['raw'].split())
    dates=set()
    for name,ids in [('discover.csv',[0,1,2,3]),('validate.csv',[4,5,6])]:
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
    assert len(dates)==5
    t=read('trials.csv')
    out=read('tests.csv')
    assert len(t)==len(out)
    assert all(a.items()<=b.items() for a,b in zip(t,out))
    print('28 unique exposures, 5 disjoint search dates,',len(out),'signed trials')
    print(Counter((r['sign'],r['repeat']) for r in out))
    assert len(read('discover.csv'))==24 and len(read('validate.csv'))==18
    for stage in ['early','late']:
        assert min(float(r['correlation']) for r in read(stage+'-offsets.csv'))>.45
    for r in out:
        v=list(map(float,r['validation'].split()))
        b=list(map(float,r['individual'].split()))
        assert len(v)==3 and len(b)==9
        if r['repeat']=='1':assert min(v)>=2 and max(v)>=4 and min(b[::3]+b[1::3])>=0
    for key in ['uv','blue']:
        for line in (root/(key+'.sha256')).read_text().splitlines():
            h,n=line.split('  ',1)
            assert hashlib.sha256((root/n).read_bytes()).hexdigest()==h,n
    assert len(read('blue.csv'))==len(read('blue-results.csv'))==0
    assert len(read('uv-results.csv'))==4 and not any(int(t['repeat']) for t in read('uv-results.csv'))
    positive={q['id'] for q in out if q['sign']=='1' and q['repeat']=='1'}
    assert positive=={'0','1','2','3','16'}
    assert sum(t['sign']=='-1' and t['repeat']=='1' for t in out)==7
    for trial in positive:
        rows=[t for t in read('centers.csv') if t['trial']==trial and t['stage']=='validate']
        assert len(rows)==3 and float(rows[0]['sep'])<.19
    assert len(read('alt.csv'))==74
    assert len(read('registration.csv'))==8
