"""Local audit of the earlier frame detections and shape measurements."""
import csv,hashlib,math
from pathlib import Path
root=Path(__file__).resolve().parent
def read(name):
    with (root/(name+'.csv')).open() as f:return list(csv.DictReader(f))
def run():
    for line in (root/'protocol.sha256').read_text().splitlines():
        sig,name=line.split('  ',1)
        assert hashlib.sha256((root/name).read_bytes()).hexdigest()==sig
    rows=read('shapes')
    assert len(rows)==242 and all(t['active']=='0' and t['ok']=='True' for t in rows)
    psf=read('psf')
    assert len(set(t['stamp'] for t in psf))==11
    axes=read('axes')
    assert len(axes)==11
    obs=set()
    for t in axes:
        v=set(t['obs'].split())
        assert not (v & obs)
        obs|=v
        e=[a for a in rows if a['oid']==t['oid'] and a['kind']=='exp']
        p={a['psf']:a for a in rows if a['oid']==t['oid'] and a['kind']=='point'}
        assert len(e)==len(p)==11
        assert all(float(a['fg'])>0 and math.hypot(float(a['fgdx']),float(a['fgdy']))<.013 and float(a['sse'])<.630*float(p[a['psf']]['sse']) for a in e)
    wide=next(t for t in axes if t['reduction']=='wide_survey')
    deep=next(t for t in read('vis') if t['tile_index']=='101284308')
    assert not set(wide['obs'].split()) & set(deep['observation_id_list'].split())
    def combine(prefix,ns=(0,1)):
        return [r for k in ns for r in read(prefix+'-'+str(k))]
    scans=[r for r in combine('scans',(0,1,2)) if not r['err']]
    assert len(scans)==len({r['name'] for r in scans})==12
    assert all(r['n']==r['total'] and len(r['sha'])==64 for r in scans)
    ranges=combine('ranges')
    assert len(ranges)==12 and all(t['confirmed']=='1' and not t['err'] for t in ranges)
    near=combine('nearby')
    raw=combine('entries',(0,1,2))
    for t in scans:
        r={a['target']:a for a in near if a['obs']==t['obs']}
        assert float(r['242']['dist'])<.032 and float(r['236']['dist'])<.024
        assert r['242']['number']!=r['236']['number']
        for k in ('242','236'):
            a=next(a for a in raw if a['name']==t['name'] and a['NUMBER']==r[k]['number'])
            assert float(a['ALPHA_J2000'])==float(r[k]['ra']) and float(a['DELTA_J2000'])==float(r[k]['dec'])
    q=read('q1-scan')
    assert len(q)==3 and all(not t['err'] and t['hdu']=='144' for t in q)
    idx={(t['dither'],t['hdu'],t['NUMBER']):t for t in read('q1-field')}
    for t in read('q1-hits'):
        a=idx[t['file'].split('-')[3],t['hdu'],t['NUMBER']]
        assert all(a[k]==t[k] for k in a if k!='dither')
    for target,n in [('242','3648'),('236','3647'),('84','3659'),('89','2029')]:
        assert any(r['target']==target and r['NUMBER']==n and r['hdu']=='138' and '-003607-00-1-' in r['file'] and float(r['dist'])<.03 for r in read('q1-hits'))
    print('Verified 12 stack catalogs, 3 Q1 frames and all 121 image and PSF comparisons. All three leads have prior detections.')
if __name__=='__main__':run()
