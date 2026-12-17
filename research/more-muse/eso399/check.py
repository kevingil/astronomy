"""Offline audit of both ESO 399-20 tests."""
import csv,hashlib
from pathlib import Path
from collections import Counter
root=Path(__file__).resolve().parent
def read(name):
    with (root/(name+'.csv')).open() as f:return list(csv.DictReader(f))
def audit():
    for file in ['central.sha256','freeze.sha256']:
        for line in (root/file).read_text().splitlines():
            digest,name=line.split('  ',1)
            assert hashlib.sha256((root/name).read_bytes()).hexdigest()==digest,name
    m=sorted(read('muse'),key=lambda r:r['t_min'])+read('bid')
    frames=[f for t in m for f in t['raw'].split()]
    assert len(frames)==len(set(frames))==38 and len(set(t['access_url'] for t in m))==11
    for name,ids in [('discover',[1,8]),('validate',[6,7,9,10]),('central-early',[0,2,3]),('central-later',[4,5])]:
        data=read(name)
        assert set(int(t['j']) for t in data)==set(ids)
        wide='central' not in name
        for j in ids:
            rows=[t for t in data if int(t['j'])==j]
            assert all(t['raw']==m[j]['raw'] and t['block']==m[j]['obs_id'] and len(t['science'])==64 for t in rows)
            assert sorted(int(t['start']) for t in rows)==(list(range(4800,9300,300)) if wide else [4938,6420,6660])
            if wide:assert float(read('registration')[j]['corr'])>.45
    for first,last in [([1,8],[6,7,9,10]),([0,2,3],[4,5])]:
        assert max(int(float(m[j]['t_min'])) for j in first)<min(int(float(m[j]['t_min'])) for j in last)
    for key,dst,count in [('trials','tests',1),('blue','blue-results',2),('uv','uv-results',5),('carbon','carbon-results',13)]:
        t,out=read(key),read(dst)
        assert len(t)==len(out)==count and all(a.items()<=b.items() for a,b in zip(t,out))
        assert all(t['repeat']=='0' for t in out if t['sign']=='1')
        assert sum(t['repeat']=='1' for t in out)==(2 if key=='carbon' else 0)
    outcomes={}
    for key in ['N','S','E','NW']:
        rows=[t for t in read('central-tests') if t['id']==key]
        assert len(rows)==8
        outcomes[key]=all(float(r['excess'])>0 for r in rows if r['stage'] in ('4','5')) and all(abs(float(r['dv']))<100 and float(r['distance'])<=.2 for r in rows if r['stage']=='later')
    assert outcomes=={'N':True,'S':True,'NW':True,'E':False}
    assert not any(t['bbox']=='1' for t in read('segments') if t['key']=='N')
    for name in ['Hα','[N II]']:
        z=[float(t['z']) for t in read('north-fits') if t['line']==name and t['r']=='0.12']
        assert len(z)==5 and abs(sum(z)/5-.025839)<.000001
    inj=read('injected')
    assert len(inj)==400
    assert Counter(t['j'] for t in inj if float(t['major'])>=float(t['data_major']))=={'2':6,'4':32}
    print('ESO 399-20 verified, 38 distinct exposures, 21 wide tests and four central regions',outcomes)
if __name__=='__main__':audit()
