from pathlib import Path
import os
os.chdir(Path(__file__).resolve().parent)
import fit
from scan import *
import fit,association,stats,nearest,ir
def same(name,rows):
    a=read(name+'.csv')
    assert len(a)==len(rows)
    for x,y in zip(a,rows):
        for k,v in y.items():
            if isinstance(v,str):assert x[k]==v
            else:assert np.isclose(float(x[k]),v,rtol=.001,atol=1.e-4,equal_nan=True),(name,k,x[k],v)
def audit():
    for t in ['initial','frozen','later','follow','compare','products','repeated']:
        for line in Path(t+'.sha256').read_text().splitlines():
            h,k=line.split('  ')
            assert sha(k)==h,k
    blocks=read('reg.csv')
    assert len({r['obs'] for r in blocks})==4
    assert len(set(t for b in blocks for t in b['raw'].split()))==8
    for b in blocks:
        a=[r for r in read('matches.csv') if r['j']==b['j'] and r['keep']=='1']
        assert len(a)==int(b['n'])>=22
        for axis in ('x','y'):assert np.isclose(float(b['s'+axis]),np.median([float(r['d'+axis]) for r in a]))
    orig=read('early-input.csv')+read('late-input.csv')
    assert len(orig)==len(read('replay.csv'))==30
    assert sorted(t['url'] for t in orig)==sorted(t['url'] for t in read('replay.csv'))
    assert len(read('early.csv'))==len(read('late.csv'))==29
    for a,b in zip(read('early.csv'),read('late.csv')):
        assert all(a[k]==b[k] for k in 'id k h i j vel score'.split())
        assert float(a['score'])>=4.5
        assert a[a['k']]==a['score']
        passed=float(b[b['k']])>=4 and any(float(a[k])>=1.5 and float(b[k])>=2.5 for k in which[b['k']])
        assert int(b['passes'])==passed==(a['id'] in ('0','4'))
    assert all(t['hdu']=='144' and not t['err'] for t in read('exposures.csv'))
    same('nearest',nearest.compare())
    s,p=fit.analyze()
    same('spectral',s);same('centroids',p)
    same('subtracted',stats.measure());same('pixels',stats.spike())
    same('ratios',association.ratios());same('split',association.double());same('lens',association.lens())
    same('light',association.measure())
    f=[r for r in read('light.csv') if r['id']=='17']
    assert len(f)==18 and all(t['bound']=='0' for t in f)
    assert all(t['bound']=='1' for t in read('light.csv') if t['id']=='4')
    assert len(np.load('optical.npz').files)==36
    assert Path('wide.pdf').read_bytes().startswith(b'%PDF')
    print('ACT J0414 wider field verified. 29 signed trials, two passes. 11 visits, four Q1 catalogs. No new-object claim.')
if __name__=='__main__':audit()
