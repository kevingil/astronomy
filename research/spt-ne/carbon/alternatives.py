from profiles import *
from collections import defaultdict
def measure(x,y,centers):
    ok=np.isfinite(y)
    if ok.sum()<25:return np.full(len(centers),np.nan)
    x,y=x[ok],y[ok]
    A=np.column_stack([np.ones(len(x)),x]+[np.exp(-.5*((x-c)/1.2)**2) for c in centers])
    fit=np.linalg.lstsq(A,y,rcond=None)[0]
    sigma=mad(y-A@fit,scale='normal')
    return fit[2:]/sigma
def work():
    raw=defaultdict(list)
    for t in read('raw.csv'):
        raw[t['id'],t['kind'],t['block']].append([float(t['wave']),float(t['value'])])
    profiles=read('profiles.csv')
    out=[]
    for t in read('results.csv'):
        if t['repeat']!='1':continue
        key=t['id']
        k=float(t['k']);l=float(t['other'])
        delta=1.25*(l-k)/2
        mid=4800+1.25*(l+k)/2
        side=air(float(t['line'])*(1+float(t['z'])))
        q=dict(id=key,sign=t['sign'],z=t['z'])
        values=[]
        for tag,group in [('early',['0','1']),('late',['2','3'])]:
            def stack(kind,center,lines):
                v=[];f=[]
                for j in group:
                    u,y=np.array(raw[key,kind,j]).T
                    v.append(u-center);f.append(y*int(t['sign']))
                _,i,h=np.intersect1d(np.rint((v[0]+center-4800)/1.25),np.rint((v[1]+center-4800)/1.25),return_indices=True)
                assert max(abs(v[0][i]-v[1][h]))<.15
                return measure((v[0][i]+v[1][h])/2,(f[0][i]+f[1][h])/2,lines)
            blue,red=stack('pair',mid,[-delta,delta])
            extra=stack('extra',side,[0])[0]
            values.extend([blue,red,extra])
            for label,val in zip(['blue','red','other'],[blue,red,extra]):q[tag+'_'+label]=val
        q['floor']=np.min(values)
        q['improvement']=min(float(r['delta']) for r in profiles if r['id']==key)
        out.append(q)
    save('alternatives.csv',out)
    print(len(out),sum(np.isfinite(r['floor']) for r in out))
    for s in ['1','-1']:
        for r in sorted([r for r in out if r['sign']==s and r['improvement']>0],key=lambda t:-t['floor'])[:3]:
            print(s,r['id'],r['floor'],r['improvement'])
if __name__=='__main__':work()
