"""Search in the gap between long-wavelength optical and Ly-alpha redshifts."""
from pathlib import Path
import sys,hashlib
sys.path.insert(0,'../uv')
import scan as uv
from scan import np,save,read,maximum_filter,air
support=np.array([1548.204,1550.781,1640.42,1660.81,1666.15,1882.71,1892.03,2326.11,2424.83,2796.354,2803.531])
def sample(k):
    l=4800+1.25*k
    f=l/1906.683
    for _ in range(2):f=f*l/air(1906.683*f)
    return f-1,(air(1908.734*f)-4800)/1.25
def interp(d,j,y,x):
    i=int(j)
    return d[i,y,x]*(1-(j-i))+d[i+1,y,x]*(j-i)
def find(d):
    out=[]
    for start in range(0,len(d)-10,64):
        ix=np.arange(max(0,start-1),min(start+65,len(d)-9))
        z,t=sample(ix)
        i=t.astype(int)
        f=(t-i).astype('f')[:,None,None]
        a,b=d[ix],d[i]*(1-f)+d[i+1]*f
        for s in [1,-1]:
            score=s*(a+b)
            ok=(score>=7.5)&(s*a>=2.5)&(s*b>=2.5)&(s*a<=2*s*b)&(s*b<=2*s*a)
            score[~ok]=0
            for n,y,x in np.argwhere(ok & (score==maximum_filter(score,(3,5,5)))):
                k=ix[n]
                if not start<=k<start+64 or k>=len(d)-10:continue
                p=np.rint((air(support*(1+z[n]))-4800)/1.25).astype(int)
                good=(p>=0)&(p<len(d))
                vals=s*d[p[good],y,x]
                if not len(vals) or vals.max()<2:continue
                h=vals.argmax()
                ra,dec=uv.w.all_pix2world(x,y,0)
                dist,near=uv.tree.query([x,y])
                out.append(dict(sign=s,k=k,y=y,x=x,ra=float(ra),dec=float(dec),z=z[n],other=t[n],line=support[good][h],channel=p[good][h],a=s*a[n,y,x],b=s*b[n,y,x],c=vals[h],score=score[n,y,x]+vals[h],sep=dist*.4,label=uv.cat[near]['label']))
    rows=[]
    for r in sorted(out,key=lambda t:-t['score']):
        if any(q['sign']==r['sign'] and abs(q['k']-r['k'])<=5 and np.hypot(q['y']-r['y'],q['x']-r['x'])<3.1 for q in rows):continue
        rows.append(dict(id=len(rows),**r))
    return rows
def digest():
    files=['../../spt-ne/carbon/protocol.md','../../spt-ne/carbon/find.py','../uv/scan.py','../../spt-ne/grid.py','../../spt-ne/search.py','trials.csv','early.csv']
    return ''.join(hashlib.sha256(Path(p).read_bytes()).hexdigest()+'  '+p+'\n' for p in files)
if __name__=='__main__':
    if not Path('freeze.sha256').exists():
        d,_=uv.stack(0)
        rows=find(d)
        print('discovery',len(rows),flush=True)
        if rows:save('trials.csv',rows)
        else:Path('trials.csv').write_text('id,sign,k,y,x,ra,dec,z,other,line,channel,a,b,c,score,sep,label\n')
        with open('freeze.sha256','x') as f:f.write(digest())
    assert Path('freeze.sha256').read_text()==digest()
    rows=read('trials.csv')
    if rows:
        d,cubes=uv.stack(2)
        for q in rows:
            k,y,x,p,s=[int(q[n]) for n in ['k','y','x','channel','sign']]
            j=float(q['other'])
            a,b,c=s*d[k,y,x],s*interp(d,j,y,x),s*d[p,y,x]
            v=np.array([[s*g[k,y,x],s*interp(g,j,y,x)] for g in cubes])
            q.update(late_a=a,late_b=b,late_c=c,blocks=' '.join('%.4f'%u for u in v.ravel()),repeat=int(min(a,b)>=2 and a+b>=6 and c>=2 and np.min(v)>0))
        save('results.csv',rows)
