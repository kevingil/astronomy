"""Measure velocities and relative line strengths in the compact knot."""
from precision import *
def measure():
    rows=[]
    for j in narrow:
        x,y,v,d,_=raw(j)
        shape_row=next(r for r in read('native-shape.csv') if r['j']==str(j) and r['line']=='Hα' and r['r']=='0.3' and r['degree']=='2')
        a,b=float(shape_row['x']),float(shape_row['y'])
        dist=np.hypot(x-a,y-b)
        for r in [.08,.12,.16]:
            mask=dist<r
            spec=d[:,mask].sum(axis=1)-mask.sum()*d[:,(dist>r+.045)&(dist<r+.12)].mean(axis=1)
            for name in ['[N II] 6548','Hα','[N II]']:
                lab=lines[name]
                sel=abs(v-lab*(1+Z)*(1+200/299792.458))<6.8
                z0=lab*(1+Z)
                u=v[sel]-z0
                data=spec[sel]
                def error(p):
                    em,sig,fl,base,slope=p
                    return data-base-slope*(u-4)-fl*np.exp(-.5*((u-em)/sig)**2)/(sig*np.sqrt(2*np.pi))
                t=least_squares(error,[4.5,1.3,data.max()*3,0,0],bounds=([1,.65,0,-np.inf,-np.inf],[8,3,np.inf,np.inf,np.inf]))
                em,sig,fl,_,_=t.x
                rows.append(dict(j=j,r=r,line=name,z=(em+z0)/lab-1,velocity=em*299792.458/z0,sigma_A=sig,flux_e20=fl,rms=np.std(t.fun)))
    save('north-fits.csv',rows)
def summed():
    rows=[]
    for stage,ids in [('first',[0,2,3]),('later',[4,5]),('all',narrow)]:
        t=stack(ids)
        for name,(dx,d) in t.items():
            if name=='[N II] 6548':continue
            vel=299792.458*dx/(lines[name]*(1+Z))
            chosen=abs(vel-200)<140
            for a,b in [(.55,1.6),(.57,1.62)]:
                r=np.hypot(X-a,Y-b)
                m=(r<.12)
                for bg,label in [((r>.16)&(r<.25),'annulus'),((r>.2)&(r<.42)&(abs(radius-np.hypot(a,b))<.1),'sector')]:
                    spec=d[:,m].mean(axis=1)-d[:,bg].mean(axis=1)
                    flux=spec[chosen].sum()
                    rows.append(dict(stage=stage,x=a,bg=label,line=name,sum=flux))
    save('north-ratios.csv',rows)
if __name__=='__main__':measure();summed()
