import csv,hashlib
from pathlib import Path
root=Path(__file__).resolve().parent
def read(f):
    with (root/f).open() as h:return list(csv.DictReader(h))
for name in ['protocol','freeze','split']:
    for line in (root/(name+'.sha256')).read_text().splitlines():
        sha,f=line.split('  ',1)
        assert hashlib.sha256((root/f).read_bytes()).hexdigest()==sha
inputs=read('../HUDF-WFSS-Center-inputs.csv')
for name,vis in [('early',{'07336001001','07336002001'}),('late',{'07336001002','07336002004'})]:
    a=read(name+'.csv')
    assert len(a)==16 and {r['name'] for r in a}=={r['name'] for r in inputs if r['visit'] in vis}
assert len({r['sha'] for r in read('early.csv')+read('late.csv')})==32
assert len(read('calibration.csv'))==4 and max(float(r['max_nm']) for r in read('calibration.csv'))<.062
t,=read('trials.csv')
q,=read('results.csv')
assert t.items()<=q.items() and q['repeat']=='0'
g=read('known.csv')[0]
assert '18090' in g['main_id'] and float(g['sep'])<.12 and abs(float(g['rvz_redshift'])-float(q['z']))<.001
assert sum(float(t['sep'])<.08 for t in read('matches.csv'))==2
assert sum(float(t['interp'])>6 for t in read('projected.csv') if t['visit']=='07336001002')==3
assert (root/'split.log').read_text().splitlines()[-1]=='trials 0'
print('HUDF, 32 detector frames, one JADES match, no surviving dither-split trials')
