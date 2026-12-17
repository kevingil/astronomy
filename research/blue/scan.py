"""Select two corroborating rest-frame blue lines in addition to [O II]."""
import sys
sys.path.insert(0,'../oxygen')
from doublet import s,field,fmt,read,save,hashlib,Path,np,maximum_filter
from collections import Counter
waves=np.array([3726.03,3728.82,3868.76,3889.05,4101.74,4340.47,4861.33])
names=['Oa','Ob','NeIII','H8','Hd','Hg','Hb']
def channels(z):
    return np.rint(((1+np.asarray(z)[...,None])*waves-4800)/1.25).astype(int)
def peaks(c):
    out=[]
    for k in range(4300,6951,32):
        zz=np.arange(k-1,min(k+32,6951)+1)*.0002
        ix=channels(zz)
        v=c[np.clip(ix,0,len(c)-1)]
        v[ix>=len(c)]=0
        for sign in (1,-1):
            a,b=sign*v[:,0],sign*v[:,1]
            oxygen=(a+b)*np.float32(2**-.5)
            lines=np.sort(sign*v[:,2:],axis=1)
            top,mid=lines[:,-1],lines[:,-2]
            score=np.minimum(8,oxygen)+np.minimum(8,top)+np.minimum(8,mid)
            mask=(np.minimum(a,b)>1)&(oxygen>=3.5)&(top>=3)&(mid>=2.2)&(score>=11.5)
            if not np.any(mask):continue
            score[~mask]=0
            for l,y,x in np.argwhere(mask&(score==maximum_filter(score,(3,5,5)))):
                if 0<l<len(zz)-1:
                    out.append((float(score[l,y,x]),sign,y,x,round(zz[l],5),sign*v[l,:,y,x].copy()))
    return sorted(out,key=lambda a:-a[0])
def early(key):
    w,tree,other=field(key)
    c=s.stack(0)
    rows=[]
    for score,sign,y,x,z,v in peaks(c):
        if any(q['sign']==sign and abs(z-q['z'])<.0015 and np.hypot(x-q['x'],y-q['y'])<3.1 for q in rows):continue
        ra,dec=w.all_pix2world(x,y,0)
        order=np.argsort(-v[2:])[:2]+2
        rows.append(dict(field=key,id=len(rows),sign=sign,x=x,y=y,z=z,ra=round(float(ra),8),dec=round(float(dec),8),
          sep=round(.4*tree.query([x,y])[0],3),dr11=round(.4*other.query([x,y])[0],3),score=round(score,3),
          first=names[order[0]],second=names[order[1]],early=fmt(v)))
    print(key,len(rows),flush=True)
    return rows
def late(key):
    field(key)
    c=s.stack(2)
    rows=[]
    for q in read('trials.csv'):
        if q['field']!=key:continue
        ix=channels(float(q['z']))
        v=int(q['sign'])*c[ix.clip(0,len(c)-1),int(q['y']),int(q['x'])]
        v[ix>=len(c)]=0
        p,r=[names.index(q[k]) for k in ['first','second']]
        ok=min(v[:2])>0 and sum(v[:2])>=3*np.sqrt(2) and min(v[p],v[r])>=2
        rows.append(dict(**q,late=fmt(v),repeat=int(ok)))
    return rows
def digest():
    return ''.join(hashlib.sha256(Path(f).read_bytes()).hexdigest()+'  '+f+'\n' for f in
                   ['protocol.md','scan.py','../oxygen/doublet.py','../spt-ne/search.py','../spt-ne/grid.py','trials.csv'])
if __name__=='__main__':
    if not Path('freeze.sha256').exists():
        save('trials.csv',early('spt-ne')+early('spt-core'))
        with open('freeze.sha256','x') as f:f.write(digest())
    assert digest()==Path('freeze.sha256').read_text()
    rows=late('spt-ne')+late('spt-core')
    save('results.csv',rows)
    print(Counter((t['field'],t['sign'],t['repeat']) for t in rows))
