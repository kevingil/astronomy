"""Audit SPT west history and predictions without a network connection."""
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
    assert len(set(raw))==len(raw)==14
    assert not set(raw).intersection(t for r in read('b-spectra') for t in r['raw'].split())
    dates=set()
    for stage,name,ids in [('early','discover',[0,1,2]),('late','validate',[3,4,5,6])]:
        rows=read(name)
        assert set(int(t['j']) for t in rows)==set(ids)
        previous=dates.copy()
        for i in ids:
            selected=[r for r in rows if int(r['j'])==i]
            assert all(r['raw']==m[i]['raw'] and r['block']==m[i]['obs_id'] for r in selected)
            assert sorted(int(r['start']) for r in selected)==list(range(4800,9300,750))
            day=int(float(m[i]['t_min']))
            assert day not in previous
            dates.add(day)
        assert min(float(t['correlation']) for t in read(stage+'-offsets'))>.45
    assert len(dates)==6
    for key,dst in [('trials','tests'),('blue','blue-results'),('uv','uv-results')]:
        t,out=read(key),read(dst)
        assert len(t)==len(out) and all(a.items()<=b.items() for a,b in zip(t,out))
        print('SPT west',key,len(out),Counter((r['sign'],r['repeat']) for r in out))
    assert {r['id'] for r in read('tests') if r['repeat']==r['sign']=='1'}=={'0','10','13','16'}
    assert not any(int(r['repeat']) for r in read('uv-results'))
    assert not read('blue-results')
    fits=[r for r in read('centers') if r['stage']=='validate']
    assert len(fits)==12 and max(float(r['arcsec']) for r in fits)<.2
    assert len({t['product'] for t in read('space')})==10
    assert len([r for r in read('cameras') if not r['error']])==10
    assert len(read('webb-images'))==2
