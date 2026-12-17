"""Exploratory paired Balmer and oxygen line search. Reuses the northeast data."""
from search import *
from retrieve import fits
from scipy.spatial import cKDTree

def pairs(a):
    best=[]
    for start in range(500,2080,24):
        z=np.arange(start,start+24)*.0002
        v=scores(a,z)
        # Look for an [O III] and H alpha pair and supporting fainter lines
        for sign in [1,-1]:
            o,h=sign*v[:,3],sign*v[:,4]
            aux=sign*v[:,[1,2]]
            stat=np.minimum(o,7)+np.minimum(h,7)+.5*np.clip(aux,-3,4).sum(1)
            ok=(o>=3)&(h>=3)&(stat>=10.5)&(np.max(aux,axis=1)>1.2)
            for k,i,j in np.argwhere(ok&(maximum_filter(stat,size=(3,5,5))==stat)):
                best.append((float(stat[k,i,j]),sign,int(i),int(j),round(float(z[k]),5),v[k,:,i,j]))
    return tabulate(best)

def check(rows):
    a=stack(2)
    t=fits.getdata(cache/'prior-tractorDR11')
    tree=cKDTree(np.array(reference().all_world2pix(t['ra'],t['dec'],0)).T)
    for r in rows:
        ix=indices(r['z'])[[3,4,1,2]]
        if ix.max()>=len(a): continue
        u=a[ix,r['i'],r['j']]*r['sign']
        dist,idx=tree.query([r['j'],r['i']])
        r.update(dr11=round(.4*dist,3),validation=' '.join('%.2f'%v for v in u),
                 keep=int(min(u[:2])>=3 and max(u[2:])>=2 and sum(u[:2])>=7))
    save(base/'pairs.csv',rows)
    print('trials',len(rows),'repeats',sum(r['keep'] for r in rows))
    for r in rows:
        if r['keep'] and min(r['sep'],r['dr11'])>.8 and r['sign']==1 and r['radius']>17:
            print(r['id'],r['ra'],r['dec'],r['z'],r['validation'])

if __name__=='__main__':
    rows=pairs(stack(0))
    save(base/'pairs-trials.csv',rows)
    check(rows)
