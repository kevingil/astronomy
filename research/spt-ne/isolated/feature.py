from native import *
from fit import fit
def scan(j,ids):
    rows=[read('results.csv')[i] for i in ids]
    waves=[];flux=[];sky=[]
    for b in bands:
        w,a,p=load(j,b)
        ix=(w>=b-.25)&(w<b+224.75)
        assert ix.sum()==180
        waves.append(w[ix])
        vals=[];bg=[]
        for t in rows:
            x,y,d=cut(w,a,p,t)
            r=np.hypot(x,y)
            use=r<.62; ann=(r>1.05)&(r<1.62)
            ref=np.nanmedian(d[:,ann],axis=1)
            vals.append(np.sum(d[ix][:,use]-ref[ix,None],axis=1))
            bg.append(use.sum()*ref[ix])
        flux.append(vals);sky.append(bg)
    print(j,len(ids),flush=True)
    return np.concatenate(waves),np.hstack(flux),np.hstack(sky)
def lines(w,d):
    a=gaussian_filter1d(d,1.26)-uniform_filter1d(d,25)
    m=np.median(np.abs(a.reshape(60,60)),axis=1)*1.4826
    q=a/np.maximum(np.repeat(m,60),np.nanmedian(m)*.7)
    q[(w>5770)&(w<6000)]=0
    maxima=np.where((maximum_filter(q,9)==q)&(q>2.7))[0]
    return [(round(w[i],2),round(q[i],1))for i in sorted(maxima,key=lambda v:-q[v])[:22]]
def run():
    ids=[379,318,15,108,129,246,34,178,205,236,150]
    with ThreadPoolExecutor(3) as pool:a=list(pool.map(lambda j:scan(j,ids),range(4)))
    w,d,s=[np.array(t) for t in zip(*a)]
    assert np.max(abs(w-w[0]))<.4
    np.savez_compressed('spectra.npz',w=w,d=d[:,:2].astype('f'),s=s[:,:2].astype('f'),ids=ids[:2])
    for k,i in enumerate(ids):
        m=lines(w.mean(0),d[:,k].mean(0))
        print(i,' '.join('%.1f/%.1f'%t for t in m[:12]))
if __name__=='__main__':run()
