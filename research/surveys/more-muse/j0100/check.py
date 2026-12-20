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
    assert not set(allframes).intersection(t for r in read('../north-muse.csv') for t in r['raw'].split())
    dates=set()
    for name,ids in [('discover.csv',[0,1,2]),('validate.csv',[3,4,5,6])]:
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
    for line in (root/'blue.sha256').read_text().splitlines():
        h,n=line.split('  ',1)
        assert hashlib.sha256((root/n).read_bytes()).hexdigest()==h,n
    assert not t and not read('blue.csv') and not read('blue-results.csv')
    assert [r['raw'] for r in read('native.csv')]==[r['raw'] for r in m]
    assert len(read('fixed.csv'))==7 and min(float(r['fixed']) for r in read('fixed.csv'))>7
    assert len(read('bands.csv'))==9
    assert len({r['name'] for r in read('frames.csv')})==48
    test=read('grism-test.csv')
    assert len(test)==405
    assert max(float(r[n]) for r in test for n in ('weak','strong','Ha'))<2
    print('Single line repeats, no pair in the grism prediction grid')
