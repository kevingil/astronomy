"""Audit the frozen two-transition predictions and the profile groups."""
from pathlib import Path
from collections import Counter
import hashlib,csv
base=Path(__file__).resolve().parent
def read(name):
    with (base/name).open() as f:return list(csv.DictReader(f))
for line in (base/'freeze.sha256').read_text().splitlines():
    h,f=line.split('  ',1)
    assert hashlib.sha256((base/f).read_bytes()).hexdigest()==h
trials=read('trials.csv')
results=read('results.csv')
assert len(trials)==len(results)==28
assert all(a.items()<=b.items() for a,b in zip(trials,results))
names=['Oa','Ob','NeIII','H8','Hd','Hg','Hb']
for r in results:
    a,b=[names.index(r[k]) for k in ('first','second')]
    v=list(map(float,r['late'].split()))
    assert a!=b and min(a,b)>=2
    assert (min(v[:2])>0 and sum(v[:2])>=3*2**.5 and min(v[a],v[b])>=2)==(r['repeat']=='1')
positive=[r for r in results if r['repeat']==r['sign']=='1']
assert len(positive)==5 and all(t['field']=='spt-core' for t in positive)
assert Counter(r['id'] for r in read('profiles.csv'))==Counter(t['id'] for t in positive for k in range(2))
print(Counter((r['field'],r['sign'],r['repeat']) for r in results))
