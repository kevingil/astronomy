import os,sys
from pathlib import Path
os.chdir(Path(__file__).resolve().parent)
from models import evaluate
from flex import test
from ridge import ridge,maxima
from host226 import score
from summarize import shapes
from base226 import *
def compare(key,rows):
    original=read(key+'.csv')
    assert len(original)==len(rows)
    for a,b in zip(original,rows):
        for k,v in b.items():
            if isinstance(v,str):assert v==a[k]
            else:assert np.isclose(float(a[k]),v,rtol=.0001,atol=1.e-5),(key,k,v,a[k])
def check():
    for m in ('prior','stages','refined','line','products'):
        for l in Path(m+'.sha256').read_text().splitlines():
            h,p=l.split('  ',1)
            assert hashlib.sha256(Path(p).read_bytes()).hexdigest()==h
    compare('shape',shapes())
    compare('optical',score())
    compare('ridge',ridge())
    compare('maxima',maxima())
    for k,r in zip(('models','profiles'),evaluate()):compare(k,r)
    compare('flex',test())
    assert len(np.load('visits.npz').files)==13
    assert len(read('centers.csv'))==192
    z=[float(t['z']) for t in read('centers.csv') if t['k'] in ('O3','Ha') and t['method']=='plane']
    assert min(z)>.40970 and max(z)<.40977
    for g in ['early','late']:
        a={}
        for k in ['O3','Ha']:
            r=next(q for q in read('shape.csv') if q['k']==k and q['lim']=='1.2' and q['group']==g and q['ell']=='0')
            a[k]=np.array([float(r[c]) for c in ['west','north']])
            assert np.linalg.norm(a[k])<.25
        assert np.linalg.norm(a['O3']-a['Ha'])<.4
    for tag in ['early','late']:
        for k in ('O3','Oa','Ha','Hb'):
            r={t['mode']:float(t['gap']) for t in read('models.csv') if t['k']==k and t['train']==tag}
            assert r['smooth']<r['two']
    assert min(float(t['dist']) for t in read('maxima.csv'))>1.47
    assert Path('trial226.pdf').read_bytes().startswith(b'%PDF')
    print('SPT 226 verified. Four transitions, two velocity models plus alternatives, 11 visit mosaics. Gas only.')
if __name__=='__main__':check()
