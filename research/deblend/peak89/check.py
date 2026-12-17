"""Offline checks of the peak 89 report and counterevidence."""
from pathlib import Path
from math import hypot
from statistics import median
import csv
root=Path(__file__).resolve().parent
def read(key,**filters):
    with (root/(key+'.csv')).open() as f:
        return [r for r in csv.DictReader(f) if all(r[k]==str(v) for k,v in filters.items())]
def check():
    assert len(read('requests'))==7
    for t in read('requests'):
        assert not t['error'] and int(t['rows'])==len(read('nearby',survey=t['name']))
    assert 1.45<min(float(t['sep']) for t in read('nearby'))<1.46
    for suf in ['q1','wide_survey']:
        rows=read('field-'+suf)
        assert len(rows)==3 and len(set(t['parent_id'] for t in rows))==1 and all(t['deblended_flag']=='1' for t in rows)
    assert len(read('field-files'))==4
    for t in read('associations'):
        assert not t['error'] and int(t['rows'])==len(read('field-'+t['name']))
    for t in read('field-files'):
        assert min(float(v['sep']) for v in read('nearby',id=t['objectid']))>1.45
    assert len(read('psfnear'))==15 and len(read('psf-test'))==12
    for band in ('VIS','Q1'):
        t=read('imaging',band=band)
        assert len(t)==3 and all(float(r['width'])>float(r['maximum']) and r['n']=='135' for r in t)
    assert all(float(t['target'])>float(t['maximum']) and int(t['n'])==12 for t in read('psf-test'))
    for t in read('psf-test'):
        vals={r['kind']:float(r['sse']) for r in read('profiles',x=406,ref=t['row'],radius=t['radius'])}
        assert max(vals['exp'],vals['gauss'])<min(vals['pair'],vals['point'])
    for k in ['exp','gauss']:
        values=[float(t['major_Re']) for t in read('profiles',kind=k,x=406)]
        stars=[float(t['major_Re']) for t in read('profiles',kind=k) if t['x']!='406']
        assert len(values)==12 and len(stars)==36 and max(stars)<.029<.044<min(values)<max(values)<.053
    assert len(read('alignment'))==240 and len(read('compact'))==108
    for m in range(3):
        v={r['line']:float(r['v']) for r in read('compact',stage='both',mode=m,id=89)}
        assert -181<v['O2']<-165 and -319<v['Hb']<-309
        t=read('stellar',stage='both',mode=m,id=89)
        assert len(t)==2 and all(.4312<=float(q['all'])<=.4314 for q in t)
        assert abs(float(read('rivals',band='all',mode=m,stage='both')[0]['z'])-.4312)<.00021
    assert max(float(q['all']) for q in read('stellar',stage='later',id=89))>.53
    assert len(read('scan'))==1501 and max(read('scan'),key=lambda r:float(r['both']))['z']=='0.4312'
    assert read('rivals',stage='both',band='blue',mode=0)[0]['z']=='0.3974'
    for t in read('maps'):
        d=hypot(float(t['x']),float(t['y']))
        assert d>=.49 if t['band']=='Ca' else d<.23
    assert (root/'peak89.pdf').read_bytes().startswith(b'%PDF')
    print('Peak 89 verified. Optical extension favored. Redshift and priority remain open.')
if __name__=='__main__':check()
