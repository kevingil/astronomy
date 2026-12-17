"""Audit the follow-up from the portable tables, without network or raw images."""
from pathlib import Path
from statistics import median
import csv, hashlib, math
root=Path(__file__).resolve().parent
def rows(stem,**where):
    with (root/(stem+'.csv')).open() as f:
        return [t for t in csv.DictReader(f) if all(t[k]==str(v) for k,v in where.items())]
def audit():
    for line in (root/'predictions.sha256').read_text().splitlines():
        sha,path=line.split('  ')
        assert hashlib.sha256((root/path).read_bytes()).hexdigest()==sha
    overlap=rows('overlap')
    assert len(overlap)==len(rows('predicted'))==16
    assert all(t['status']=='200' and t['error']=='' and float(t['fg'])==float(t['bg'])==0 for t in overlap)
    assert len(set(t['block'] for t in overlap))==4
    for m in rows('vizier'):
        p=root/f"../../../ab/catalog/SW-{m['key']}.tsv"
        assert 60-float(m['offset'])>17 and hashlib.sha256(p.read_bytes()).hexdigest()==m['normalized_sha']
        assert float(m['nearest'])>6.83
    z=rows('coverage')
    assert len(z)==54 and len(rows('coverage',in_cone=1))==7
    assert sum(bool(t['vizier_sep']) for t in z)==7 and sum(bool(t['ned_sep']) for t in z)==31
    assert all(bool(t['vizier_sep'])==(t['in_cone']=='1') for t in z)
    assert min(abs(float(t['rvz_redshift'])-.32047) for t in z)>.053
    assert 6.83<min(float(t['sep']) for t in z)<6.84
    assert 'J041113.22-481905.5' in (root/'cone2.tsv').read_text()
    assert len(rows('wider',key='cone2',n=1))==1
    for label,photo in [('SPE-deep','phot-deep_survey'),('SPE-wide_survey','phot-wide'),('q1-spectro_zcatalog_spe_galaxy_candidates','img-q1-phz_photo_z')]:
        t=rows(label)
        assert len(t)==5 and all(float(v['spe_z'])>.438 for v in t)
        assert set(v['object_id'] for v in t)=={rows(photo)[0]['object_id']}
    t=rows('phot-deep_survey')[0]
    assert round(float(t['phz_mode_1']),3)==.340 and round(float(t['phz_mode_2']),3)==.421
    assert len(rows('joint'))==80
    values=[]
    for ps in rows('localpsf'):
        for r in (14,19):
            for order in (1,2):
                t=rows('joint',psf=ps['index'],radius=r,order=order)
                assert len(t)==5 and all(v['ok']=='True' and v['active']=='0' and min(float(v[k]) for k in ('bg1','bg2'))>0 for v in t)
                s={v['kind']:float(v['sse']) for v in t}
                assert s['exp']<s['gauss']<s['pair']<s['point']<s['single']
                values.append(s['exp']/s['point'])
    assert len(values)==16 and .295<median(values)<.297
    for v in rows('joint'):
        if v['major_re']:
            assert .101<float(v['major_re'])<.114 and .066<float(v['minor_re'])<.075 and 74<float(v['pa'])<80
    assert len(rows('exchange'))==170
    for stage in ('early','later'):
        for line in ('OII','Hb','weak','OIII','Ha'):
            t=rows('exchange',stage=stage,line=line)
            assert len(t)==17 and max(float(v['fg_sse']) for v in t)<.35*min(float(v['bg_sse']) for v in t)
    assert len(rows('distances'))==32
    for t in rows('distances',ap=.6):
        if t['line'] in ['Ha','OIII']:
            assert .32044<float(t['vac_z'])<.32050 and 1729<float(t['dl_mpc'])<1730
    assert len(rows('centers'))==len(rows('gmos'))==len(rows('gmoscat'))==7
    for t in rows('centers'):
        key=t['name']
        assert len(rows('astro',name=key))==int(t['n'])>=25 and int(t['detections'])==1
        assert rows(key+'-cat',NUMBER=t['id']) and rows(key+'-prov',filename=key+'.fits')
        name=key+'_reducedStack.fits'
        assert rows('gmos',name=name)[0]['sha']==rows('gmoscat',name=name)[0]['sha']
    c=rows('color',ok=1)
    assert len(c)==28 and .70<float(c[0]['delta'])<.72 and float(c[0]['parallel'])>.70
    assert max(float(t['delta']) for t in c[1:])<.35
    assert (root/'evidence.pdf').read_bytes().startswith(b'%PDF')
    print('Passed peak 242 follow-up. 54 redshifts, 80 optical fits, 10 emission maps, 7 image stacks. No priority inference.')
if __name__=='__main__':audit()
