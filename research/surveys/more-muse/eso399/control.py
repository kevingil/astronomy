"""Inject the central broad Hα light profile into nearby spectra integrated around Hα."""
from precision import *
from scipy.ndimage import map_coordinates
def simulate(j):
    x,y,_,_,m=raw(j)
    core=.5*(m['blue']+m['red'])
    halo=np.median(core[(np.hypot(x,y)>.32)&(np.hypot(x,y)<.4)])
    p=(core-halo)/(core.max()-halo)
    fits=read('native-shape.csv')
    def center(line):
        t=next(r for r in fits if r['j']==str(j) and r['line']==line and r['r']=='0.3' and r['degree']=='2')
        return [float(t[n]) for n in ['x','y','major','minor']]
    u,v,w,h=center('red')
    a,b,major,minor=center('Hα')
    img=m['Hα']
    scale=.02542
    def template(c,d):
        r=(x-c+u-x[0,0])/scale
        s=(y-d+v-y[0,0])/scale
        return map_coordinates(p,[s,r],order=3)
    # Match the observed core flux in a 0.1 arcsecond aperture with local annulus.
    def flux(f):
        r=np.hypot(x-a,y-b)
        return np.mean(f[r<.10])-np.mean(f[(r>.15)&(r<.21)])
    gain=flux(img)/flux(template(a,b))
    shape.X,shape.Y=x,y
    rows=[]
    for k in range(80):
        t=k*np.pi*2/80
        c,d=a+.445*np.cos(t),b+.318*np.sin(t)
        if d+.21>y.max():continue
        z=img+gain*template(c,d)
        fit0=fit(z,c,d,.21,2)
        sep=np.hypot(fit0['x']-c,fit0['y']-d)
        obj=fit(img,a,b,.21,2)
        rows.append(dict(j=j,k=k,dx=c-a,dy=d-b,sep=sep,height=fit0['amplitude'],major=fit0['major'],minor=fit0['minor'],data_major=obj['major'],data_minor=obj['minor']))
    return rows
if __name__=='__main__':
    rows=[r for j in narrow for r in simulate(j)]
    save('injected.csv',rows)
    for j in narrow:
        sel=[r for r in rows if r['j']==j and r['sep']<.05 and r['height']>3]
        print(j,len(sel),np.median([r['major'] for r in sel]),sel[0]['data_major'],sum(r['major']>=r['data_major'] for r in sel))
