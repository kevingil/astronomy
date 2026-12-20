from prepare import *
from collections import Counter
d=(dest/'mastcone.json').read_bytes()
assert hashlib.sha256(d).hexdigest()==next(t for t in read('archive.csv') if t['key']=='mastcone.json')['sha']
resp=json.loads(d)
assert resp['status']=='COMPLETE'
rows=resp['data']
print(Counter(t['obs_collection'] for t in rows))
save('mast.csv',[{k:t[k] for k in ['obsid','obs_collection','instrument_name','proposal_id','obs_id','filters','dataproduct_type','t_exptime','dataRights']} for t in rows])
