"""Local adapter of the J0411 carbon trial search."""
from gather import *
import screen as uv
from scipy.ndimage import maximum_filter
def air(l):
    q=(1.e4/l)**2
    return l/(1+1.e-8*(8342.13+2406030/(130-q)+15997/(38.9-q)))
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
                out.append(dict(sign=s,k=k,y=y,x=x,ra=float(ra),dec=float(dec),z=z[n],other=t[n],line=support[good][h],channel=p[good][h],a=s*a[n,y,x],b=s*b[n,y,x],c=vals[h],score=score[n,y,x]+vals[h],sep=dist*uv.step,label=uv.cat[near]['label']))
    rows=[]
    for r in sorted(out,key=lambda t:-t['score']):
        if any(q['sign']==r['sign'] and abs(q['k']-r['k'])<=5 and np.hypot(q['y']-r['y'],q['x']-r['x'])<3.1 for q in rows):continue
        rows.append(dict(id=len(rows),**r))
    return rows
