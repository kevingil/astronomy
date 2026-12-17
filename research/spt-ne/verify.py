"""Verify both signed searches offline using only repository files."""
import csv,hashlib
from collections import Counter
from pathlib import Path

base=Path(__file__).resolve().parent
def read(f):
    with f.open() as stream:
        return list(csv.DictReader(stream))

raw=set()
for folder,total,positive,negative,reps,negs in [(base,221,8,7,6,3),(base.parent/'spt-core',52,6,7,2,3)]:
    for line in (folder/'freeze.sha256').read_text().splitlines():
        sha,name=line.split('  ')
        assert hashlib.sha256((folder/name).read_bytes()).hexdigest()==sha,name
    for stage in ['discover','validate']:
        inputs=read(folder/f'{stage}.csv')
        assert len(inputs)==40
        assert len(set(t['science'] for t in inputs))==40
        for j in sorted(set(t['j'] for t in inputs)):
            subset=[t for t in inputs if t['j']==j]
            assert sorted(int(t['start']) for t in subset)==list(range(4800,9300,225))
            assert len(set(t['raw'] for t in subset))==1
            frames=set(subset[0]['raw'].split())
            assert frames and not raw.intersection(frames)
            raw.update(frames)
    a=read(folder/'discoveries.csv')
    b=read(folder/'validation.csv')
    assert len(a)==len(b)==total
    assert all(r.items()<=t.items() for r,t in zip(a,b))
    outer=[r for r in b if float(r['radius'])>22]
    for sign,n,m in [('1',positive,reps),('-1',negative,negs)]:
        selected=[r for r in outer if r['sign']==sign]
        assert len(selected)==n and sum(int(r['repeated']) for r in selected)==m
    print(folder.name,len(a),'frozen hypotheses checked')
assert len(raw)==16
assert sum(int(r['found']) for r in read(base/'injections.csv'))==22
assert any(t['id']=='84' and t['release']=='11' and t['objid']=='10305' and float(t['sep'])<.37 for t in read(base/'legacy.csv'))
print('Exposure provenance, trial identity, controls and DR11 exclusion passed')
gs=base.parent/'gs347'
for line in (gs/'freeze.sha256').read_text().splitlines():
    sha,name=line.split('  ')
    assert hashlib.sha256((gs/name).read_bytes()).hexdigest()==sha,name
gs_raw=set()
for stage in ['discover','validate']:
    inputs=read(gs/f'{stage}.csv')
    for j in sorted(set(t['j'] for t in inputs)):
        subset=[t for t in inputs if t['j']==j]
        assert sorted(int(t['start']) for t in subset)==list(range(4800,9300,750))
        assert len(set(t['raw'] for t in subset))==1
        frames=set(subset[0]['raw'].split())
        assert frames and not (raw|gs_raw).intersection(frames)
        gs_raw.update(frames)
assert len(gs_raw)==10
trial=read(gs/'trials.csv')
tests=read(gs/'tests.csv')
assert len(trial)==len(tests)==15
assert all(r.items()<=t.items() for r,t in zip(trial,tests))
assert sum(t['repeat']=='1' and t['sign']=='1' for t in tests)==3
assert max(float(t['sep']) for t in tests if t['sign']=='1')<.48
print('GS347 split, 15 hypotheses and Webb proximity checked')
