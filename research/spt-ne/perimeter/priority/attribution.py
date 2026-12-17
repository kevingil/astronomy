"""Exploratory position exchange test for previously selected emission maps."""
from joint import *
from astropy.cosmology import Planck18
def vac(a):
    # Refractive index in standard air (Morton 2000), solved at vacuum wavelength.
    v=a
    for _ in range(4):
        s=(1e4/v)**2
        v=a*(1+.0000834254+.02406147/(130-s)+.00015998/(38.9-s))
    return v
def distances():
    rows=[]
    for r in read('../native.csv'):
        if r['line'] not in ('Ha','OIII','weak','Hb'):continue
        z=vac(float(r['air']))/vac(float(r['rest']))-1
        rows.append(dict(j=r['j'],ap=r['ap'],line=r['line'],air_z=r['z'],vac_z=z,
                         dl_mpc=Planck18.luminosity_distance(z).value,
                         da_mpc=Planck18.angular_diameter_distance(z).value,
                         lookback_gyr=Planck18.lookback_time(z).value))
    save('distances.csv',rows)
def compare():
    center=read('../results.csv')[0]
    a=-np.array(offset(center['ra'],center['dec']))
    b=a+np.array(offset(*bg))
    maps=np.load(cache/'perimeter-lines.npz')
    y,x=np.mgrid[-27:28,-27:28]*.1
    t=np.hypot(x-(a[0]+b[0])/2,y-(a[1]+b[1])/2)<1.65
    x,y=x[t],y[t]
    # Project out a common tilted background and require nonnegative emission.
    Q,_=np.linalg.qr(np.stack([np.ones_like(x),x,y],axis=1))
    def project(d):return d-(d@Q)@Q.T
    def bank(p,delta):
        du,dv=delta
        r2=(x-p[0]-du)**2+(y-p[1]-dv)**2
        return project(np.vstack([np.exp(-.5*r2/np.arange(.23,1.811,.02)[:,None]**2),-r2]))
    out=[]
    for f in read('../positions.csv'):
        line,stage=f['line'],f['stage']
        if stage=='both':continue
        d=project(maps[f'0-{line}-{stage}'][t].astype(float))
        def fit(g):
            c=np.maximum(g@d,0)/(g*g).sum(axis=1)
            sse=((d-g*c[:,None])**2).sum(axis=1)
            return sse.min(),.23+.02*sse.argmin() if sse.argmin()<len(sse)-1 else "limit"
        for j in range(-1,16):
            angle=j*np.pi/8
            delta=np.array([np.cos(angle),np.sin(angle)])*(.12 if j>=0 else 0)
            sa,wa=fit(bank(a,delta))
            sb,wb=fit(bank(b,delta))
            out.append(dict(stage=stage,line=line,direction=j,west=delta[0],north=delta[1],fg_sse=sa,bg_sse=sb,ratio=sa/sb,fg_sigma=wa,bg_sigma=wb))
    save('exchange.csv',out)
    for j in [-1,0]:
        print('ratio',np.percentile([r['ratio'] for r in out if np.sign(r['direction'])==j or j==0 and r['direction']>0],[0,50,100]))
    for v in out[::17]:
        rows=[r for r in out if (r['stage'],r['line'])==(v['stage'],v['line'])]
        print(v['stage'],v['line'],max(r['fg_sse'] for r in rows)/min(r['bg_sse'] for r in rows),v['bg_sigma'])
if __name__=='__main__':
    distances()
    compare()
