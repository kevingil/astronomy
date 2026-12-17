import os
from pathlib import Path
os.chdir(Path(__file__).resolve().parent)
from maps import *
import colors, lines, testlines, control, robustness
def compare(table,rows):
    old=read(table+'.csv')
    assert len(old)==len(rows),table
    for a,b in zip(old,rows):
        assert a.keys()==b.keys()
        for k,v in b.items():
            if a[k]!=str(v):assert np.isclose(float(a[k]),float(v),atol=1e-5), (table,k,a[k],v)
def verify():
    for f in ['initial.sha256','secondary.sha256','derived.sha256']:
        for row in Path(f).read_text().splitlines():
            h,k=row.split('  ')
            assert hashlib.sha256(Path(k).read_bytes()).hexdigest()==h,k
    a=read('inputs.csv')
    assert len(a)==5 and len({r['obs'] for r in read('../reg.csv')})==4
    assert len({t['sha'] for t in read('spatial.csv')})==25
    assert all(int(t['count'])==3681 for t in a)
    assert len({r['band'] for r in read('imaging.csv')})==8
    assert len(read('frames.csv'))==82 and len(set(t['date'] for t in read('headers.csv')))==41
    assert len(read('pilot.csv'))==48
    compare('lines',lines.run())
    compare('secondary',testlines.measure())
    compare('control',control.score(np.load('controls.npz')))
    compare('omit',robustness.omit())
    refs,q=colors.run()
    compare('colors',q);compare('psf',refs);compare('centers',robustness.centroids())
    for group in ['early','late','all']:
        for method in ['raw','plane']:
            for window in ['full','trim']:
                t=[r for r in read('lines.csv') if r['group']==group and r['method']==method and r['window']==window]
                assert min(t,key=lambda a:float(a['rms']))['model']=='OII'
    assert not any(float(t['contrast'])>=5 and t['line']!='OIIb' and t['group']=='all' for t in read('control.csv'))
    assert Path('act192.pdf').read_bytes().startswith(b'%PDF')
    print('ACT 192 verified. Five MUSE products, 25 spatial controls maps, eight imaging bands. Redshift provisional.')
if __name__=='__main__':verify()
