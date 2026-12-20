import os
from pathlib import Path
os.chdir(Path(__file__).resolve().parent)
from coverage import *
from measure import main
from offset import compare
tab=read('coverage.csv')
assert len(tab)==60
assert len({x['target'] for x in tab})==len(tab)
assert len([x for x in tab if int(x['public'])>0])==5
assert next(x for x in tab if x['target']=='Control WFI07')['inside']=='107'
assert all(int(x['records'])==0 for x in tab if x['target'].startswith(('SPT ','ACT ')))
assert all(int(t['n'])==int(t['total']) for t in read('cones.csv'))
for t in tab:
    q=next(p for p in read('cones.csv') if p['ra']==t['cone_ra'] and p['dec']==t['cone_dec'])
    assert float(q['radius'])>separation(*map(float,[t['ra'],t['dec'],q['ra'],q['dec']]))
assert all(int(t['public'])==int(t['inside']) for t in tab)
assert inside(0.,0.,'POLYGON 359.99 -.01 0.01 -.01 0.01 .01 359.99 .01')
assert not inside(.2,0.,'POLYGON 359.99 -.01 0.01 -.01 0.01 .01 359.99 .01')
assert read('sample.csv')[0]['http']=='206'
products=read('images.csv')
assert len(set(t['dataURL'] for t in products))==len(products)==36
assert sum(t['calib_level']=='2' for t in products)==16
for i,t in enumerate(products):
    if t['calib_level']=='3' and 'REBELS' not in t['targets']:continue
    with np.load(f'cut{i:02d}.npz') as d:
        for j,k in enumerate(t['targets'].split('|')):
            z=d[f'z{j}']
            assert z.shape==(53,53)
            assert (np.isfinite(z).sum()==0)==('REBELS' in k)
            scale=np.sqrt(abs(np.linalg.det(d[f'mat{j}'])))
            assert (.10<scale<.12) if t['calib_level']=='2' else (.054<scale<.056)
paths=[Path(x+'.csv') for x in ('measurements','individual','offset')]
before=[p.read_bytes() for p in paths]
assert len(main())==6
compare()
assert [p.read_bytes() for p in paths]==before
print('Roman coverage and measured pixel checks passed')
