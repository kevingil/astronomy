from contrast import *
from resolved import lines
from astropy.io.votable import parse_single_table
z0=.32047
tr={'OII':3727.42,'Hg':4340.47,'Hb':4861.33,'weak':4958.91,'OIII':5006.84,'HeI':5875.62,'OI':6300.3,'Ha':6562.8,'NII':6583.45,'S1':6716.44,'S2':6730.82}
def one(j):
    filt=parse_single_table(cache/'prior-svo').to_table()
    lam,through=[np.array(filt[t],float) for t in filt.colnames[:2]]
    band=np.trapezoid(through/lam,lam)
    meta=next(t for t in read('size.csv') if t['radius']=='5' and t['background']=='quadratic')
    ra,dec=float(meta['ra']),float(meta['dec'])
    dx=(center[0]-ra)*3600*np.cos(np.deg2rad(dec))
    dy=(dec-center[1])*3600
    rows=[]
    jobs={name:min(bands,key=lambda b:abs(rest*(1+z0)-b-112.5)) for name,rest in tr.items()}
    for b in sorted(set(jobs.values())):
        w,d,xy=load(j,b)
        y,x=np.indices(d.shape[1:])
        r=np.hypot(.2*(x-xy[0])-dx,.2*(y-xy[1])-dy)
        sky=np.nanmedian(d[:,(r>1.55)&(r<2.2)],axis=1)
        for ap in [.6,1.2]:
            sel=r<ap
            g=np.nansum(d[:,sel]-sky[:,None],axis=1)
            for name,rest in tr.items():
                if jobs[name]!=b:continue
                l=rest*(1+z0)
                use=abs(w-l)<22
                info=lines(w[use],g[use],name,l,rest)
                info['z']=(1+z0)*(1+info['velocity']/299792.458)-1
                f=info['flux']*1e-20*l*np.interp(l,lam,through,left=0,right=0)*1e32/2.99792458e18/band
                rows.append(dict(j=j,ap=ap,line=name,rest=rest,air=rest*(1+info['z']),nJy=f,**info))
    return rows
if __name__=='__main__':
    with ThreadPoolExecutor(2) as pool:q=[r for h in pool.map(one,range(4)) for r in h]
    save('native.csv',q)
    for j in range(4):
        for ap in [.6,1.2]:
            t=[r for r in q if r['j']==j and r['ap']==ap]
            print(j,ap,round(sum(r['nJy'] for r in t)),[(r['line'],round(r['z'],6),round(r['contrast'],1)) for r in t if r['line'] in ('OII','OIII','Hb','weak','Ha')])
