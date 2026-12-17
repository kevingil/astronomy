"""Offline audit of both signed trials, detector inputs and native line profiles."""
import hashlib,csv
from collections import Counter
from pathlib import Path
root=Path(__file__).resolve().parent
def read(p):
    with p.open() as f:return list(csv.DictReader(f))
for path in [root,root.parents[1]/'spt-core/carbon']:
    for row in (path/'freeze.sha256').read_text().splitlines():
        sha,file=row.split('  ')
        assert hashlib.sha256((path/file).read_bytes()).hexdigest()==sha
    for key in ['early','late']:
        inputs=read(path/(key+'.csv'))
        assert len(inputs)==40 and inputs==read(path.parent/'uv'/(key+'.csv'))
    trials=read(path/'trials.csv')
    tests=read(path/'results.csv')
    profiles=read(path/'profiles.csv')
    assert len(trials)==len(tests)
    repeats=[]
    for q,t in zip(trials,tests):
        assert q.items()<=t.items()
        a,b,c=[float(t[k]) for k in ['a','b','c']]
        assert min(a,b)>=2.5 and a+b>=7.49999 and .5<=a/b<=2 and c>=2
        a,b,c=[float(t[k]) for k in ['late_a','late_b','late_c']]
        if min(a,b)>=2 and a+b>=6 and c>=2 and min(map(float,t['blocks'].split()))>0:repeats.append(t['id'])
    assert repeats==[t['id'] for t in tests if t['repeat']=='1']
    assert sorted((r['id'],r['stage']) for r in profiles)==sorted((k,s) for k in repeats for s in ['early','late'])
    good=Counter(r['id'] for r in profiles if r['sign']=='1' and float(r['delta'])>5)
    assert {k for k,v in good.items() if v==2}==({'70','95'} if path==root else set())
    print(path.parent.name,'carbon',len(trials),Counter((t['sign'],t['repeat']) for t in tests))
    fixed=read(path/'location-tests.csv')
    assert len(fixed)==len(read(path/'locations.csv'))
    for r in fixed:
        h,c,o,v=[float(r[k]) for k in ['late_h','late_c','late_o','late_v']]
        assert int(h>=4 and c>=3 and max(o,v)>=2)==int(r['repeat'])
    assert len(read(path/'location-lines.csv'))==10*sum(int(t['repeat']) for t in fixed)
pos=read(root/'position.csv')
assert len(pos)==4 and min(int(t['count']) for t in pos)>=25
assert all(.28<float(t['sep'])<.41 for t in pos)
z=read(root/'distance.csv')[0]
assert abs(float(z['z'])-2.6627)<.0001 and abs(float(z['luminosity_Gpc'])-22.54)<.01
assert len(read(root/'gas.csv'))==60
assert len(read(root/'controls.csv'))==18 and len(read(root/'tail.csv'))==42
assert len(read(root/'angular-flux.csv'))==4*3*3*72
angles=read(root/'angles.csv')
assert len(angles)==6*72 and {t['rank'] for t in angles if t['angle']=='45'}=={'1'}
assert len(read(root/'euclid.csv'))==10 and len(read(root/'redshifts.csv'))==25
sources=read(root/'dr1-spectra.csv')+read(root/'q1-spectra.csv')
assert len(sources)==9 and min(float(t['sep']) for t in read(root/'euclid.csv') if t['id'] in {q['objectid'] for q in sources})>2.2
for path in [root,root.parents[1]/'spt-core/carbon']:
    assert len(read(path/'alternatives.csv'))==sum(int(t['repeat']) for t in read(path/'results.csv'))
assert len(read(root/'component-spectra.csv'))==14400
assert len(read(root/'absorption.csv'))==24
for q in read(root/'compare.csv'):
    if q['line']=='CIII':
        assert (float(q['contrast'])>2.8 if q['component']=='gas' else abs(float(q['contrast']))<1.)
refs=read(root/'figure-matches.csv')
assert len(refs)==len({(t['u'],t['v']) for t in refs})==25
assert sorted(float(t['error']) for t in refs)[12]<1.2
assert len(read(root/'figure-targets.csv'))==4
