from scan import *
def half(r):return int(r['name'].split('_')[2])%2
def pick(k,odd):return [r for r in records if axis(r)[1]==k and half(r)==odd]
def position(r,ra,dec,l):
    x,y=frames[r['name']].all_world2pix(ra,dec,0,quiet=True)
    a,b=displacement(x,y,l,axis(r))
    return x,y,x+a,y+b
def field(r,ra,dec,l,pad=0):
    x,y,u,v=position(r,ra,dec,l)
    return (x>=-pad)&(y>=-pad)&(x<=2047+pad)&(y<=2047+pad)&(u>=35-pad)&(v>=35-pad)&(u<=2012+pad)&(v<=2012+pad)
def seedmask(t,x,y):
    x,y,l=np.broadcast_arrays(x[:,None],y[:,None],2.56+np.arange(19)*.03)
    ra,dec=sky(t,x,y,l)
    m=field(t,ra,dec,l,50)
    for k in 'RC':
        for odd in [0,1]:
            n=sum(field(r,ra,dec,l,50).astype(int) for r in pick(k,odd))
            m &= n>=2
    return np.where(m)
def measure(a,b,l,k,odd,line,just_count=False):
    vals=[]
    for r in pick(k,odd):
        x,y,u,v=position(r,a,b,l*lines[line])
        ok=(x>=0)&(y>=0)&(x<=2047)&(y<=2047)&(u>=35)&(v>=35)&(u<=2012)&(v<=2012)
        if just_count:vals.append(ok)
        else:
            z=map_coordinates(data(r['name']),[v,u],order=1)
            vals.append(np.where(ok,z,np.nan))
    if just_count:return np.sum(vals,axis=0)
    with warnings.catch_warnings():
        warnings.simplefilter('ignore',RuntimeWarning)
        return np.where(np.isfinite(vals).sum(axis=0)>=2,np.nanmedian(vals,axis=0),np.nan)
def search(t,x,y,l,s):
    a,b=sky(t,x,y,l)
    f=dict(ra=a,dec=b,wave=l,sign=s,x=x,y=y)
    def coords():return f['ra'],f['dec'],f['wave']
    def keep(m):
        for k in f:f[k]=f[k][m]
        return bool(m.any())
    if not keep(field(t,*coords())):return []
    for k in 'CR':
        for line in ['strong','weak']:
            z=measure(*coords(),k,1,line)*f['sign']
            f[k+'_'+line]=z
            if not keep(z>=(3.5 if line=='strong' else 1)):return []
    if not keep(np.maximum(f['R_weak'],f['C_weak'])>=1.8):return []
    for k in 'RC':
        for line in lines:
            for odd in [0,1]:
                n=measure(*coords(),k,odd,line,True)
                f[k+str(odd)+line]=n
                if not keep(n>=2):return []
        f[k+'_Hb']=measure(*coords(),k,1,'Hb')*f['sign']
    f['score']=sum(f[k+'_'+line] for k in 'RC' for line in ['strong','weak'])
    return [dict({k:v[i] for k,v in f.items()},seed=t['name']) for i in range(len(f['ra']))]
def collect(t):
    d=data(t['name'])
    y,x=np.concatenate([np.argwhere((d*s>=4)&(d*s==maximum_filter(d*s,5))) for s in [1,-1]]).T
    s=np.sign(d[y,x]).astype(int)
    i,j=seedmask(t,x,y)
    rows=[]
    for begin in range(0,len(i),2000):
        a,b=np.broadcast_arrays(i[begin:begin+2000,None],j[begin:begin+2000,None]*30+np.arange(-15,15))
        m=(b>=0)&(b<=540)
        a,b=a[m],b[m]
        if len(a):rows.extend(search(t,x[a],y[a],2.56+b*.001,s[a]))
    print(t['name'],len(x),len(i),len(rows),flush=True)
    return rows
if __name__=='__main__':
    rows=distinct([row for t in pick('R',1) for row in collect(t)])
    print('trials',len(rows))
    if rows:store('split-trials.csv',rows)
