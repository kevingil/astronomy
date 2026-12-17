"""Offline inventory, exposure overlap and metadata checks."""
from inventory import *
from collections import Counter
obs=read('observations.csv')
assert len(obs)==int(read('requests.csv')[0]['n'])==10871
targets=[r for r in obs if '-o' in r['obs_id'] and '_t' in r['obs_id'] and r['s_ra'] and r['s_dec']]
pairs=read('pairs.csv')
assert len(targets)==324 and len(pairs)==89
assert len({t['target'] for t in pairs})==16
assert len({t[k] for t in pairs for k in ('c','r')})==83
assert sum(float(t['gap'])>0 for t in pairs)==86
print('10,871 observations, 324 target records, 89 candidate pairings, 83 distinct observation IDs')
seen=set()
for name in ['SMACSPROTO','HUDF-WFSS-Center','REBELS-25','A370']:
    files=read(name+'-inputs.csv')
    assert len(files)==len(set(r['name'] for r in files))==(64 if name=='A370' else 32)
    assert not seen.intersection(r['name'] for r in files)
    seen.update(r['name'] for r in files)
    assert {t['ref'] for t in files}=={r['ref'] for r in read(name+'-models.csv')}
    for t in files:
        assert t['name'].endswith('_bsub.fits') and len(t['sha'])==64
    ids=Counter((t['module'],t['grism'],t['visit']) for t in files)
    print(name,ids)
