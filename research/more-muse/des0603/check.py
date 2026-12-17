"""Audit Carousel history and predictions without a network connection."""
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
    assert len(set(raw))==len(raw)==16
    dates=set()
    for stage,name,ids in [('early','discover',[0,1]),('late','validate',[2,3])]:
        rows=read(name)
        assert set(int(t['j']) for t in rows)==set(ids)
        previous=dates.copy()
        for i in ids:
            selected=[r for r in rows if int(r['j'])==i]
            assert all(r['raw']==m[i]['raw'] and r['block']==m[i]['obs_id'] for r in selected)
            assert sorted(int(r['start']) for r in selected)==list(range(4800,9300,300))
            day=int(float(m[i]['t_min']))
            assert day not in previous
            dates.add(day)
        assert min(float(t['correlation']) for t in read(stage+'-offsets'))>.45
    assert len(dates)==2
    for key,dst in [('trials','tests'),('blue','blue-results'),('uv','uv-results'),('carbon','carbon-results')]:
        t,out=read(key),read(dst)
        assert len(t)==len(out) and all(a.items()<=b.items() for a,b in zip(t,out))
        print('Carousel',key,len(out),Counter((r['sign'],r['repeat']) for r in out))
    for line in (root/'replication.sha256').read_text().splitlines():
        h,n=line.split('  ',1)
        assert hashlib.sha256((root/n).read_bytes()).hexdigest()==h,n
    old=read('independent-wcs')
    assert len(old)==2 and all(float(t['corr'])>.45 for t in old)
    raw.extend(a for t in old for a in t['raw'].split())
    assert len(raw)==len(set(raw))==24
    assert len(read('rep-data'))==6
    assert all(t['raw']==old[int(t['i'])]['raw'] for t in read('rep-data'))
    cross=read('cross')
    assert len(cross)==90
    assert len([t for t in cross if t['sign']==t['repeat']=='1'])==20
    assert len([t for t in cross if t['sign']=='-1' and t['repeat']=='1'])==27
    r=next(t for t in read('tests') if t['id']=='2')
    assert r['sign']==r['repeat']=='1' and float(r['z'])==.4956
    lines=read('fits')
    assert len(lines)==32
    z=[sum(float(t['z']) for t in lines if int(t['k'])==k)/4 for k in [7488,7417,7270]]
    assert max(abs(v-.49562) for v in z)<.00005
    assert abs(z[0]-float(read('distance')[0]['z']))<1e-8
    assert len(read('replication'))==84
    rep=[float(r['score']) for r in read('replication') if r['label']=='peak']
    assert rep[0]<5 and rep[3]>10 and rep[2]<0 and rep[5]<0
    assert len(read('independent'))==5 and len(read('shape'))==12
    assert len(read('psf'))==32 and len(read('ties'))==32
    gain=[float(t['gain']) for t in read('injections') if t['profile']=='star' and float(t['scale'])==1.]
    assert gain[0]>0 and gain[1]<0
    assert max(float(t['rate']) for t in read('budget'))<.11
    assert float(read('legacy-objects')[0]['dist'])>1.2
    assert read('dr10-objects')[1]['label']=='2667'
    assert 2.83<float(read('dr10-objects')[1]['dist'])<2.85
    for item in ['evidence','member','footprint','exposures','shape']:
        assert (root/(item+'.png')).read_bytes()[:4]==b'\x89PNG'
    for line in (root/'prediction.sha256').read_text().splitlines():
        h,n=line.split('  ',1)
        assert hashlib.sha256((root/n).read_bytes()).hexdigest()==h,n
    assert 1.42<float(read('euclid-objects')[0]['distance'])<1.43
    test=read('prediction')[0]
    assert float(test['amplitude'])>5*float(test['scatter']) and int(test['gain_above'])==6
    assert len(read('vis-controls'))==276
    rows=read('sensitivity')
    assert len(rows)==10
    assert all(float(t['ratio'])>5 and int(t['gain_above'])>2 for t in rows if t['band']=='VIS')
    assert all(abs(float(t['ratio']))<1 for t in rows if t['band']!='VIS')
