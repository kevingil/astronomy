"""Run the cross-filter audit using only the archived manifests and measurements."""
from pathlib import Path
import csv,hashlib
from collections import Counter
root=Path(__file__).resolve().parent
def read(f):
    with (root/(f+'.csv')).open() as h:return list(csv.DictReader(h))
for f in ['protocol','freeze','controls']:
    for line in (root/(f+'.sha256')).read_text().splitlines():
        sha,name=line.split('  ',1)
        assert hashlib.sha256((root/name).read_bytes()).hexdigest()==sha
inputs=read('../A370-inputs')
assert len(inputs)==len(set(t['name'] for t in inputs))==64
assert len(read('calibration'))==16 and max(float(t['max_nm']) for t in read('calibration'))<.4
allrows=[]
for band in ['F300M','F335M','F410M','F460M']:
    subset=read(band)
    assert len(subset)==16 and {r['name'] for r in subset}=={r['name'] for r in inputs if r['band']==band}
    allrows.extend(subset)
assert len(set(r['sha'] for r in allrows))==64
trials,results,summary=map(read,['trials','results','summary'])
assert len(trials)==len(results)==len(summary)==64
assert Counter(r['sign'] for r in trials)=={'1':49,'-1':15}
for t,q,r in zip(trials,results,summary):
    assert t.items()<=q.items() and t['id']==r['trial']
    assert min(float(t[k+'_strong']) for k in 'RC')>=3.5
    assert min(int(t[k+'_Ha_n']) for k in 'RC')>=2
    u,v=sorted(float(t[k+'_weak']) for k in 'RC')
    assert u>=1 and v>=1.8
    u,v=sorted(float(q[k+'_Ha']) for k in 'RC')
    assert int(u>=2.5 and v>=4)==int(q['repeat'])==int(r['repeat'])
offset={r['trial'] for r in summary if r['sign']=='1' and float(r['sep'])>.15}
assert len(offset)==9 and Counter(t['trial'] for t in read('stamps'))=={k:2 for k in offset}
assert len(read('matches'))==64*16
assert len(read('controls'))==49 and len(read('offsets'))==4096
assert [t['trial'] for t in summary if t['repeat']=='1']==['6']
assert len(read('aliases'))==13 and read('gaia')[0]['source_id']=='2496829931305321856'
assert max(float(r['sep']) for r in read('motion'))<.023
full=[t for t in read('offsets') if int(t['n'])==49]
assert len(full)==2145 and sum(float(t['maximum'])>=1 for t in full)==3
assert sum(float(t['maximum'])>=max(float(q['score']) for q in read('controls')) for t in full)==2
print('Abell 370, 64 detector frames, 64 predictions, one Gaia foreground match, 4096 control shifts')
for line in (root/'balmer.sha256').read_text().splitlines():
    sha,name=line.split('  ',1)
    assert hashlib.sha256((root/name).read_bytes()).hexdigest()==sha
assert (root/'balmer.log').read_text().splitlines()[-1]=='supported 0'
assert len(read('two-line'))==5
pos=[r for r in read('two-line-matches') if r['sign']=='1']
assert len(pos)==3 and max(float(t['gaia']) for t in pos)<.12
