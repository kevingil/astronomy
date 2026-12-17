"""Extract broad spectra for alternative identifications in the original data."""
from profiles import *
from scipy.ndimage import median_filter,gaussian_filter1d,maximum_filter1d
def measure(ids):
    out=[]
    for b in uv.bands:
        for j in range(4):
            v,a,xy=uv.grid.load(j,b)
            for t in ids:
                cx,cy=xy+[2*(int(t['x'])-70),2*(int(t['y'])-70)]
                y,x=np.indices(a.shape[1:])
                f=extract(v,a,(x-cx)*.2,(y-cy)*.2,0,0)
                ix=np.rint((np.arange(b,b+225,1.25)-v[0])/1.25).astype(int)
                out.extend(dict(id=t['id'],block=j,wave=v[k],flux=f[k]) for k in ix)
        print(b,flush=True)
    save('wide.csv',out)
def lines(t):
    raw=read('wide.csv')
    v=np.arange(4800,9300,1.25)
    a=np.array([[float(q['flux']) for q in raw if q['id']==t and int(q['block'])==j] for j in range(4)])
    clean=np.nan_to_num(a)
    f=gaussian_filter1d(clean-median_filter(clean,(1,41)),1.05,axis=1)
    scatter=1.4826*median_filter(abs(f),size=(1,129))
    score=f/np.maximum(scatter,.25*np.median(scatter))
    score[:,(v>=5777)&(v<=5992)]=0
    h=score.sum(axis=0)/2
    return [dict(id=t,wave=v[k],contrast=h[k],blocks=' '.join('%.2f'%z for z in score[:,k])) for k in np.where((h>4)&(h==maximum_filter1d(h,7))&(np.sum(score>0,axis=0)>=3))[0]]
if __name__=='__main__':
    ids=[t for t in read('results.csv') if t['id'] in sys.argv[1:]]
    if not Path('wide.csv').exists():measure(ids)
    save('features.csv',[r for q in ids for r in lines(q['id'])])
