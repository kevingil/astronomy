from pathlib import Path
import os,sys
os.chdir(Path(__file__).resolve().parent)
from compare import *
from reject import fit
from slits import distance
from persistent import stats
def compare(filename,calc):
    obs=read(filename+'.csv')
    assert len(obs)==len(calc)
    for t,z in zip(obs,calc):
        for k,v in z.items():
            if isinstance(v,str):assert t[k]==v
            else:assert np.isclose(float(t[k]),v,rtol=1.e-5,atol=2.e-6),(filename,k,t[k],v)
def audit():
    for m in ['initial','second','optical','saved']:
        for row in Path(m+'.sha256').read_text().splitlines():
            h,p=row.split('  ')
            assert hashlib.sha256(Path(p).read_bytes()).hexdigest()==h,p
    ids=read('cube.csv')
    assert sorted(ids[-1]['obs_id'].split(', '))==sorted(t['obs_id'] for t in ids[:-1])
    assert len({t['prov'] for t in read('bands.csv')})==1
    assert len(read('bands.csv')[0]['prov'].split())==8
    a=np.load('reduction.npz')
    reg=np.array([[float(t[c]) for c in ('dx','dy')] for t in read('alignment.csv') if t['keep']=='1'])
    pred=np.array([float(read('bands.csv')[0][c]) for c in ('x','y')])+np.median(reg,axis=0)
    assert len(reg)==28 and np.allclose(pred,a['center'])
    scores,j=measurements(a)
    assert j[1]==2 and max(t['score'] for t in scores[1:])<3
    compare('scores',scores)
    compare('coverage',distance())
    compare('bridge',testbridge())
    compare('wings',profiles(a))
    compare('pixels',fit()+fit('rerun'))
    compare('persistent',stats())
    assert not any(int(t['pass_test']) for t in read('host.csv') if t['k']=='VIS')
    d=np.load('slices.npz')
    for t in read('velocity.csv'):
        k=t['group']
        v=d[k+'vel'].clip(-5,5).sum(0)
        z=d[k+'spatial'].clip(-5,5).sum(0)
        assert np.isclose(v[60],z[6,6]) and np.isclose(v[60],float(t['score']))
        assert np.argmax(v)*15-900==int(t['vbest'])
        y,x=np.unravel_index(np.argmax(z),z.shape)
        assert np.allclose([(x-6)*.2,(y-6)*.2],[float(t['west']),float(t['north'])])
        assert list(np.where(d[k+'other'][1:]>v[60]+1e-5)[0]+1)==[198,219]
    print('379 | combined cube and 432 controls, companion maps, 11 visits, 3 VIS exposures in two reductions verified')
if __name__=='__main__':audit()
