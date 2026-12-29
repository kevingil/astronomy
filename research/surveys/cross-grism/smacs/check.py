import csv,hashlib
from collections import Counter
from pathlib import Path
base=Path(__file__).resolve().parent
def read(path):
    with (base/path).open() as h:return list(csv.DictReader(h))
for line in (base/'freeze.sha256').read_text().splitlines():
    sha,name=line.split('  ',1)
    assert hashlib.sha256((base/name).read_bytes()).hexdigest()==sha
r=sorted([r for r in read('../SMACSPROTO-inputs.csv') if r['module']=='A'],key=lambda r:float(r['start_mjd']))
assert len(r)==16 and all(float(p['end_mjd'])<float(q['start_mjd']) for p,q in zip(r,r[1:]))
frames=[]
for group,ids in [('early',{'02101','09101'}),('late',{'04101','11101'})]:
    file=read(group+'.csv')
    assert {r['name'].split('_')[1] for r in file}==ids
    assert [t['sha'] for t in file]==[t['sha'] for t in read('pilot-'+group+'.csv')]
    frames.extend(file)
assert {t['name'] for t in frames}=={t['name'] for t in r}
assert len({t['sha'] for t in frames})==len(frames)==16
assert all(float(r['max_nm'])<.007 for r in read('calibration.csv'))
q=read('trials.csv')
out=read('results.csv')
matches=read('matches.csv')
assert len(q)==len(out)==len(matches)==87
for i,j,k in zip(q,out,matches):
    assert i.items()<=j.items()<=k.items()
    a,b=sorted(float(j['late_'+axis+'_weak']) for axis in 'RC')
    assert (a>=1 and b>=2 and min(float(j['late_'+axis+'_strong']) for axis in 'RC')>=3)==(j['repeat']=='1')
reps=[r for r in matches if r['repeat']=='1']
assert Counter(r['sign'] for r in reps)=={'1':40,'-1':15}
assert [r['id'] for r in reps if r['sign']=='1' and float(r['sep'])>.12]==['57']
assert len(read('stamp.csv'))==3
print('SMACS module A, 16 nonoverlapping integrations, 87 fixed predictions, 40 positive and 15 negative repeats')
