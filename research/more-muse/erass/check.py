"""Audit eRASS history and predictions without a network connection."""
from pathlib import Path
import hashlib,csv
from collections import Counter
root=Path(__file__).resolve().parent
def read(name):
    with (root/(name+'.csv')).open() as f:return list(csv.DictReader(f))
if __name__=='__main__':
    for line in (root/'freeze.sha256').read_text().splitlines():
        h,n=line.split('  ',1)
        assert hashlib.sha256((root/n).read_bytes()).hexdigest()==h,n
    m=read('muse')
    raw=[t for r in m for t in r['raw'].split()]
    assert len(set(raw))==len(raw)==17
    dates=set()
    for stage,name,ids in [('early','discover',[0,1,2]),('late','validate',[3,4,5])]:
        rows=read(name)
        assert set(int(t['j']) for t in rows)==set(ids)
        previous=dates.copy()
        for i in ids:
            selected=[r for r in rows if int(r['j'])==i]
            assert all(r['raw']==m[i]['raw'] and r['block']==m[i]['obs_id'] for r in selected)
            assert sorted(int(r['start']) for r in selected)==list(range(4800,9300,450))
            day=int(float(m[i]['t_min']))
            assert day not in previous
            dates.add(day)
    assert len(dates)==5
    for key,dst in [('trials','tests'),('blue','blue-results'),('uv','uv-results'),('carbon','carbon-results')]:
        t,out=read(key),read(dst)
        assert len(t)==len(out) and all(a.items()<=b.items() for a,b in zip(t,out))
        print('eRASS',key,len(out),Counter((r['sign'],r['repeat']) for r in out))
    assert len(read('catalog'))>200 and len(read('registration'))==6
    assert not any(r['repeat']=='1' for r in read('uv-results'))
    pos=[r for r in read('carbon-results') if r['repeat']==r['sign']=='1']
    assert len(pos)==13
    assert all(0.39<((.055*(int(t['x'])-28)-1.074)**2+(.055*(int(t['y'])-28)+.815)**2)**.5<.85 for t in pos)
    assert len(read('centers'))==6*len(pos)
    assert len(read('aperture'))==6 and len(read('quasar'))==6
    assert len(read('spectra'))==21606
    for t in read('calcium'):
        if t['target'].endswith('south') and t['group'] in ['early','late','all']:
            assert abs(float(t['z'])-.7698)<.001 and min(float(t[k]) for k in ['depth1','depth2'])>.4
    assert len(read('stellar'))==80
    assert all(abs(float(t['z'])-.777)<.0005 for t in read('magnesium'))
    widths=read('widths')
    assert len(widths)==20
    assert min(float(t['fwhm']) for t in widths if t['target'] in ('south','north'))>.16
    assert max(float(t['fwhm']) for t in widths if t['target'] in ('star','B'))<.13
