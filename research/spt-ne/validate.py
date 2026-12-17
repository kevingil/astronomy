from search import base,cache,read,save,stack,np,names,indices,sys
from scipy.stats import norm
from hashlib import sha256

locked = ['protocol.md','retrieve.py','grid.py','search.py','discover.csv','discoveries.csv','validate.py']

def digest():
    return ''.join(sha256((base/f).read_bytes()).hexdigest()+'  '+f+'\n' for f in locked)

def validate():
    assert (base/'freeze.sha256').read_text()==digest()
    d=stack(2)
    visits=[np.concatenate([np.load(cache/f'grid-{j}-{b}.npy') for b in range(4800,9300,225)]) for j in [2,3]]
    rows=read(base/'discoveries.csv')
    for r in rows:
        i,j,sign=[int(r[k]) for k in ['i','j','sign']]
        order=np.argsort([-sign*float(r[k]) for k in names])[:3]
        ix=indices(float(r['z']))[order]
        assert np.all((ix>=0)&(ix<len(d)))
        a=sign*d[ix,i,j]
        by_visit=sign*np.array([v[ix,i,j] for v in visits])
        tail=norm.sf(a.sum()/np.sqrt(3))*len(rows)
        ok=bool(min(a)>=2 and max(a)>=4 and np.all(by_visit[:,:2]>0) and tail<.001)
        ctrl=sign*d[ix]
        r.update(lines=' '.join(names[k] for k in order),validation=' '.join('%.2f'%v for v in a),
                 individual=' '.join('%.2f'%v for v in by_visit.ravel()),p_ref=min(1,float(tail)),
                 n_field=int(np.sum((ctrl.min(axis=0)>=2)&(ctrl.max(axis=0)>=4))),
                 repeated=int(ok))
    save(base/'validation.csv',rows)

if __name__=='__main__':
    if sys.argv[1]=='freeze':
        with open(base/'freeze.sha256','x') as f:
            f.write(digest())
    else:
        validate()
