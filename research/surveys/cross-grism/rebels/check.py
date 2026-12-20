"""Check exposure separation, final tables, sensitivity counts and source positions offline."""
import hashlib,csv
from pathlib import Path
from collections import Counter
root=Path(__file__).resolve().parent
def read(f):
    with (root/f).open() as h:return list(csv.DictReader(h))
for line in (root/'freeze.sha256').read_text().splitlines():
    sha,f=line.split('  ',1)
    assert hashlib.sha256((root/f).read_bytes()).hexdigest()==sha
inputs=sorted([r for r in read('../REBELS-25-inputs.csv') if r['module']=='A'],key=lambda t:float(t['start_mjd']))
assert all(float(a['end_mjd'])<float(b['start_mjd']) for a,b in zip(inputs,inputs[1:]))
records=[]
for f,groups in [('early',{'03101','11101'}),('late',{'06101','14101'}),('independent',{'02101','04101'})]:
    rows=read(f+'.csv')
    assert len(rows)==8 and {t['name'].split('_')[1] for t in rows}==groups
    records.extend(rows)
assert len({r['sha'] for r in records})==len(inputs)==24
assert {t['name'] for t in inputs}=={t['name'] for t in records}=={t['name'] for t in read('strips.csv')}
trials,results,follow,cat=[read(f+'.csv') for f in ['trials','results','follow','matches']]
assert len(trials)==len(results)==len(follow)==len(cat)==12
for a,b,c,d in zip(trials,results,follow,cat):
    assert a.items()<=b.items()<=c.items()<=d.items()
    u,v=sorted(float(b['late_'+k+'_weak']) for k in 'RC')
    assert (u>=1 and v>=2 and min(float(b['late_'+k+'_strong']) for k in 'RC')>=3)==(b['repeat']=='1')
    u,v=sorted(float(c['visit'+k+'_weak']) for k in '01')
    assert (c['repeat']==c['eligible']=='1' and u>=1 and v>=2 and min(float(c['visit'+k+'_strong']) for k in '01')>=3)==(c['third']=='1')
assert [t['id'] for t in cat if t['third']=='1']==['4']
assert [t['id'] for t in cat if t['sign']==t['repeat']=='1' and float(t['sep'])>.19]==['3','9']
assert len(read('native.csv'))==144
assert len(read('psf.csv'))==35
assert abs(float(read('scale.csv')[0]['sep_arcsec'])-.45984)<.0001
assert all(float(t['rms_pix'])<.1 for t in read('joint.csv'))
flags=max(read('quality.csv'),key=lambda t:float(t['maximum']))
assert flags['dq']=='4' and '04101_00002' in flags['name']
for band,n,k in [('F200W',320,71),('F410M',156,0),('F444W',156,7)]:
    rows=[r for r in read('injections.csv') if r['band']==band]
    assert len(rows)==n and sum(int(r['larger']) for r in rows)==k
print('REBELS-25, 24 nonoverlapping exposures, 12 predictions, one known source passes all stages, 632 morphology tests')
segments=read('segments.csv')
extractions=read('extracted.csv')
assert len(segments)==2 and len(extractions)==24
for s,label,prefix,n in zip(segments,['422','663'],['jw06036','jw06480'],[16,8]):
    assert s['0_label']==s['3_label']==label
    rows=[t for t in extractions if t['name'].startswith(prefix)]
    assert len(rows)==n and all(label not in t['ids'].split() for t in rows)
    assert all(int(t['matched_subset'])<=int(t['count']) and not int(t['within_08']) for t in rows)
for r in read('pipeline.csv'):
    rows=sorted([t for t in read('extracted-inputs.csv') if t['name']==r['name']],key=lambda t:int(t['start']))
    end=0
    for t in rows:
        assert int(t['start'])==end and len(t['sha'])==64
        end+=int(t['n'])
    assert end>80000000
phot=read('continuum.csv')
assert len(phot)==32 and {r['controls'] for r in phot}=={'421'}
assert len(read('apertures.csv'))==6*423 and len(read('growth.csv'))==19
for prog in ['6036','6480']:
    north={(r['band'],r['stat']):r for r in phot if r['program']==prog and r['peak']=='north'}
    uv=north['F200W','inner']
    assert float(uv['contrast'])>3 and int(uv['higher'])==0
    assert abs(float(north['F200W','excess']['contrast']))<1
    assert abs(float(north['F090W','inner']['contrast']))<2
fits=read('deblend-raw.csv')
assert len(fits)==24*33*2 and {t['name'] for t in fits}=={t['name'] for t in records}
assert len(read('retained.csv'))==36
joint=read('deblend.csv')
assert len(joint)==108
for t in joint:
    assert int(t['controls'])==30
    if t['stage']=='all' and t['peak']=='north':
        if t['line']=='4960':
            assert int(t['higher'])==int(t['program']=='6480')
        if t['line']=='Hb':assert float(t['contrast'])<2.5
