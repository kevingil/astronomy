from pathlib import Path
from collections import Counter
import csv,math
root=Path(__file__).resolve().parent
def read(f):
    with (root/f).open() as h:return list(csv.DictReader(h))
assert len({r['name'] for r in read('frames.csv')})==6
assert all(abs(float(r['delta']))<.16 and r['date']=='2022-08-11' for r in read('qso.csv'))
scores={(r['group'],r['name']):float(r['score']) for r in read('scores.csv')}
assert len(scores)==54 and scores['reg-last','OIII']<2 and scores['reg-first','OIII']>2
assert scores['reg-all','OIII']>4 and scores['reg-all','weak']>2
for r in read('../velocity.csv'):
    controls=[float(q['length']) for q in read('../velocity-controls.csv') if q['phase']==r['phase']]
    assert len(controls)==int(r['controls'])
    assert sum(k>=float(r['length']) for k in controls)==int(r['larger'])
    assert (float(r['length'])>float(r['p99']))==(r['phase']=='early')
    q=next(t for t in read('../crosslines.csv') if t['phase']==r['phase'] and t['line']=='OIII')
    assert math.isclose(float(r['length']),float(q['length']))
print('J0224 grism and velocity controls checked')
