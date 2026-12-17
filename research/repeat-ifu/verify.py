"""Offline checks of frozen lists, coverage and numerical claims."""
import csv,hashlib,math
from collections import Counter
from datetime import datetime
from pathlib import Path
root=Path(__file__).resolve().parent
def read(name):
    with (root/name).open() as f:return list(csv.DictReader(f))
for name in ['freeze.sha256','carbon.sha256','../oxygen/freeze.sha256']:
    path=root/name
    for l in path.read_text().splitlines():
        h,p=l.split('  ',1)
        assert hashlib.sha256((path.parent/p).read_bytes()).hexdigest()==h,p
trials=read('trials.csv')
assert trials==[r for r in read('peaks.csv') if r['keep']=='1']
visits=read('visits.csv')
for i in range(20):
    a,b=visits[2*i:2*i+2]
    assert a['visit']!=b['visit'] and a['association']!=b['association']
    assert (datetime.fromisoformat(b['begin'])-datetime.fromisoformat(a['end'])).total_seconds()>=43200
    for r in [a,b]:
        src=read(r['phase']+'.csv')[i]
        assert src['sci_sha']==r['sci_sha'] and src['date']==r['begin'] and r['idx']==str(i)
results=read('results.csv')
assert len(trials)==len(results)==len(read('shifted.csv'))==92
for r,t,s in zip(results,trials,read('shifted.csv')):
    assert t.items()<=r.items() and s['repeat']==r['repeat']
    a=list(map(float,r['late'].split()))
    v=[a[0],a[1],a[int(r['balmer'])]]
    assert int(r['covered'])==all(math.isfinite(x) for x in v)
    if all(abs(x-y)>.006 for x,y in zip(v,[4,2,2])):
        assert int(r['repeat'])==all(x>=y for x,y in zip(v,[4,2,2]))
assert Counter(t['sign'] for t in trials)=={'1':65,'-1':27}
assert Counter(t['sign'] for t in results if t['repeat']=='1')=={'1':21,'-1':2}
assert sum(int(t['covered']) for t in results)==89
n=read('native.csv')
ds=read('distance.csv')
for i in ['4','8']:
    z=[float(t['z']) for t in n if t['idx']==i and t['line']=='OIII']
    d=next(t for t in ds if t['idx']==i and t['shift']=='center')
    assert abs(sum(z)/2-float(d['z']))<1e-7 and len(z)==2
assert len(read('carbon.csv'))==3 and max(float(t['score']) for t in read('carbon.csv'))<1.4
assert len(set(t['data_sha'] for t in read('alma-cubes.csv') if not t['error']))==5
o=read('../oxygen/results.csv')
assert len(o)==359
assert Counter(t['sign'] for t in o if t['repeat']=='1')=={'1':104,'-1':162}
assert len(read('../oxygen/profiles.csv'))==66
print('Verified 20 visit pairs, 92 fixed predictions, gas redshifts, 5 ALMA windows and 359 SPT tests')
