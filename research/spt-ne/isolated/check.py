from pathlib import Path
import csv,hashlib,math
from collections import Counter
import numpy as np
root=Path(__file__).resolve().parent
def read(name):
    with (root/(name+'.csv')).open() as f:return list(csv.DictReader(f))
def audit():
    for manifest in ['freeze.sha256','prior-test.sha256']:
        for line in (root/manifest).read_text().splitlines():
            digest,p=line.split('  ',1)
            assert hashlib.sha256((root/p).read_bytes()).hexdigest()==digest,p
    assert np.load(root/'mask.npy').sum()==17663
    a,b=read('trials'),read('results')
    assert len(a)==len(b)==453 and all(t.items()<=v.items() for t,v in zip(a,b))
    assert all(not 5770<float(t['lam'])<6000 for t in a)
    assert Counter((t['sign'],t['repeat']) for t in b)=={('1','1'):183,('1','0'):28,('-1','1'):207,('-1','0'):35}
    assert all(np.isfinite(float(t[k])) for t in b for k in ['score','b0','b1','b2','b3','last'])
    assert b[379]['lam']=='7058.75' and min(float(b[379][k]) for k in ['b0','b1','b2','b3'])>4
    d=read('local')
    assert len(d)==183 and len(read('native'))==732
    distant=[t for t in d if float(t['near'])>1]
    clear=[t for t in distant if t['assoc']=='0']
    assert (len(distant),len(clear))==(64,21)
    assert [t['id'] for t in clear if int(t['blocks'])>=3]==['379']
    near=[float(r['dist']) for r in read('stacks')+read('stack-retry') if r['id']=='379']
    assert len(near)==12 and 1.78<min(near)<1.79
    z=np.load(root/'compact.npz')['flux'].astype(float)
    assert z.shape==(4,5,433) and np.isfinite(z).all()
    for i,data in enumerate([z[:2],z[2:],z]):
        f=data.mean(0)
        med=np.median(f[:,1:],axis=1)
        v=(f-med[:,None])/(np.median(abs(f[:,1:]-med[:,None]),axis=1)[:,None]*1.482602218505602)
        r=read('supports')[i*5:i*5+5]
        assert np.allclose([float(t['score']) for t in r],v[:,0],atol=1e-4)
        joint=np.clip(v[1:],-5,5).sum(0)
        assert sum(joint[1:]>=joint[0])==int(read('joint')[i]['larger'])==[3,3,2][i]
    assert np.where(v[:,0]>3)[0].tolist()==[0,2]
    q=next(t for t in read('../../ab/muse/ne-tests') if t['id']=='225')
    assert math.hypot((float(q['ra'])-62.8170103)*2394,(float(q['dec'])+48.3168455)*3600)<.09
    assert (root/'signal.pdf').read_bytes().startswith(b'%PDF')
    print('SPT single features verified. 453 trials, 183 positive repeats. Trial 379 recovers 225. Companion test fell short.')
if __name__=='__main__':audit()
