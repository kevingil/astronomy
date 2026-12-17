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
    assert len(set(allframes))==len(allframes)==12
    assert not set(allframes).intersection(t for r in read('../south/muse.csv') for t in r['raw'].split())
    dates=set()
    for name,ids in [('discover.csv',[0,1,2]),('validate.csv',[3,4,5])]:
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
    print('12 unique exposures, 5 disjoint search dates,',len(out),'signed trials')
    print(Counter((r['sign'],r['repeat']) for r in out))
    assert len(t)==1 and out[0]['repeat']=='1' and out[0]['neighbor']=='490'
    rec=read('revised-tests.csv')
    assert len(rec)==1
    assert all(rec[0][k]==out[0][k] for k in ('i','j','z','sign','neighbor','validation','repeat'))
    assert {r['science'] for r in read('revised.csv')}=={r['science'] for r in read('discover.csv') if r['j']=='0'}
