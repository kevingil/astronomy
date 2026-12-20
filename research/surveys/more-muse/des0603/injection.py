"""Compare spatial extent against injected unresolved sources in nearby patches."""
from shape import *
from scipy.ndimage import shift
def test():
    # Refit normalization, gradient and center for each hypothesis.
    # Leave the other exposure's shape fixed. Use the empirical star and a slightly broadened variant.
    points=star()
    grid=np.arange(-10,11)
    v,u=np.meshgrid(grid,grid,indexing='ij')
    keep=np.hypot(u,v)<=8.5
    vv,uu=v[keep],u[keep]
    controls=[]
    tables=[]
    shapes=[r for r in read('shape.csv') if r['name'].startswith('00') and r['r']=='0.19']
    for n,t in enumerate([t for t in read('independent.csv') if t['filter']=='F200LP']):
        time=t['time']
        row=next(r for r in read('alignment.csv') if r['label']==time)
        dx,dy=float(row['dx']),float(row['dy'])
        d=individual(t)
        noise=mad(d.ravel(),scale='normal',nan_policy='omit')
        mu=np.nanmedian(d)
        d=np.clip((d-mu)/noise,-4,5)
        a1=shapes[1-n]
        theta=np.deg2rad(float(a1['pa'])+90)
        def models(mode):
            mat=[]
            for x0 in range(-3,4):
                for y0 in range(-3,4):
                    a,b=uu-x0-dx,vv-y0-dy
                    if mode=='extended':
                        sx=float(a1['major'])/.025/2.35482
                        sy=float(a1['minor'])/.025/2.35482
                        light=np.exp(-.5*(((a*np.cos(theta)+b*np.sin(theta))/sx)**2+((b*np.cos(theta)-a*np.sin(theta))/sy)**2))
                    else:
                        light=map_coordinates(points,[280+b,280+a],order=1)
                        light=(light-np.nanmedian(points[268:293,268:293]))
                        if mode=='broad':light=np.exp(-.5*(a*a+b*b)/(.132/.025/2.35482)**2)
                    mat.append(light/light.max())
            return np.array(mat)
        def project(z):
            A=np.stack([uu,vv,np.ones_like(uu)]).T
            return z-(z@A)@np.linalg.pinv(A)
        emp=project(models('star'));broad=project(models('broad'));ext=project(models('extended'))
        def fit(m,b):
            dots=np.maximum(0,m@b.T)
            den=np.sum(m**2,axis=1)
            delta=dots**2/den[:,None]
            return np.max(delta,axis=0),np.max(dots/den[:,None],axis=0)
        blocks=[]
        locations=[]
        for i,j in [(0,0)]+[(i,j) for i in range(-11,12) for j in range(-11,12) if np.hypot(i,j)>2]:
            z=d[287+vv+j*20,280+uu+i*20]
            if np.isfinite(z).mean()<.90:continue
            if (i or j) and np.nanmedian(z)>1.5:continue
            locations.append((i*.5,j*.5))
            blocks.append(np.nan_to_num(z))
        assert locations[0]==(0,0)
        raw=project(np.array(blocks))
        base=fit(emp,raw[:1])[1][0]
        for mode,template in [('star',emp),('wide',broad)]:
            for strength in [.75,1.,1.5]:
                z=raw.copy()
                z[1:]+=base*strength*template[24]
                e,h=fit(ext,z)
                s=np.maximum(fit(emp,z)[0],fit(broad,z)[0])
                values=e-s
                high=np.sum(values[1:]>=values[0])
                print(time,mode,strength,round(base,2),round(values[0],2),high,len(z)-1)
                tables.append(dict(time=time,profile=mode,scale=strength,peak=base,gain=values[0],at_least=high,controls=len(z)-1))
                if strength==1:
                    controls.extend(dict(time=time,profile=mode,x=p[0],y=p[1],improvement=q) for p,q in zip(locations,values))
    save('injections.csv',tables)
    save('injection-controls.csv',controls)
if __name__=='__main__':test()
