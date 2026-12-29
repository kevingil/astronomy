from scan import *
def score(a,b):
    return np.minimum(np.minimum(a,b)/2.5,np.maximum(a,b)/4)
if __name__=='__main__':
    rng=np.random.default_rng(3538)
    theta=rng.uniform(0,2*np.pi,4096)
    rho=np.sqrt(rng.uniform(1,36,len(theta)))
    east=rho*np.sin(theta);north=rho*np.cos(theta)
    rows=[r for r in table('results.csv') if r['sign']=='1']
    vals=[]
    original=[]
    for r in rows:
        b=float(r['dec'])+north/3600
        a=float(r['ra'])+east/(3600*np.cos(np.deg2rad(float(r['dec']))))
        l=np.full_like(b,float(r['wave']))
        z=score(*[sample(a,b,l,r['hydrogen'],k,'Ha') for k in 'RC'])
        orig=score(*[float(r[k+'_Ha']) for k in 'RC'])
        vals.append(z);original.append(orig)
    valid=np.isfinite(vals)
    maxima=np.nanmax(vals,axis=0)
    full=valid.all(axis=0)
    counts=valid.sum(axis=0)
    print('positive',len(rows),'maximum',max(original),'pass',sum(v>=1 for v in original))
    print('all retained',full.sum(),'pass',np.sum(full&(maxima>=1)),'as high',np.sum(full&(maxima>=max(original))))
    out=[dict(id=r['id'],score=v,n=np.isfinite(z).sum(),pass_count=np.sum(z>=1),higher=np.sum(z>=v),higher_global=np.sum(full&(maxima>=v))) for r,v,z in zip(rows,original,vals)]
    store('controls.csv',out)
    store('offsets.csv',[dict(east=x,north=y,n=c,maximum=m) for x,y,c,m in zip(east,north,counts,maxima)])
