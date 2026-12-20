import scan
from scan import *
def selection(t,x,y,l,s,ha):
    a,b=sky(t,x,y,l)
    band=t['band']
    f=dict(ra=a,dec=b,wave=l,sign=s,x=x,y=y)
    def coords():return f['ra'],f['dec'],f['wave']
    def keep(m):
        for k in f:f[k]=f[k][m]
        return bool(m.any())
    u,v=frames[t['name']].all_world2pix(a,b,0,quiet=True)
    if not keep(inside(t,u,v,l)):return []
    for line,source,cut in [('strong',band,3.5),('Ha',ha,2.5)]:
        for k in 'CR':
            z=sample(*coords(),source,k,line)*f['sign']
            f[k+'_'+line]=z
            if not keep(z>=cut):return []
    if not keep(np.maximum(f['R_Ha'],f['C_Ha'])>=4):return []
    for k in 'RC':
        for line in ['weak','Hb']:
            f[k+'_'+line]=sample(*coords(),band,k,line)*f['sign']
    weak=f['R_weak']+f['C_weak']
    hb=f['R_Hb']+f['C_Hb']
    f['support']=((weak>2)&(hb>=0)&(weak+hb>4)).astype(int)
    f['score']=sum(f[k+'_'+line] for k in 'RC' for line in ['strong','Ha'])
    return [dict({k:v[i] for k,v in f.items()},seed=t['name'],oxygen=band,hydrogen=ha) for i in range(len(f['ra']))]
if __name__=='__main__':
    scan.measure=selection
    rows=[r for band,ha,lo,hi in windows for t in pick(band,'R') for r in collect(t,ha,lo,hi)]
    for label,subset in [('two-line',rows),('supported',[r for r in rows if r['support']])]:
        out=distinct(subset)
        print(label,len(out),flush=True)
        if out:store(label+'.csv',out)
