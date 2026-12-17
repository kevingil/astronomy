from layers import *
from scipy.optimize import least_squares
def fit(x,z):
    good=np.isfinite(z)
    x,z=x[good],z[good]
    def fn(p):
        a,b,c,d,e=p
        return a*np.exp(-.5*((x-b)/c)**2)+d+e*x-z
    f=least_squares(fn,[np.ptp(z),0,.6,np.median(z),0],bounds=([0,-1.4,.18,-np.inf,-np.inf],[np.inf,1.4,2.1,np.inf,np.inf]))
    a,b,c,d,e=f.x
    return dict(center=b,width=2.355*c,height=a,scatter=np.std(f.fun))
def one(j):
    a,b,dir,_,off=field('NE')
    k=5250
    f=np.load(dir/f'{j}-{k}.npz')
    cube=f['flux']
    assert hashlib.sha256(cube.tobytes()).hexdigest()==read(dir/f'{j}-{k}.csv')[0]['science']
    w=WCS(fits.Header.fromstring(f['h'].item()))
    u0,v0=np.array(w.all_world2pix(a,b,0))-[float(off[j][c]) for c in ['dx','dy']]
    q,u=np.indices(cube.shape[1:])
    xx=(u-u0)*.2
    yy=(q-v0)*.2
    v=f['wave']-3727.42*1.431
    ref=np.nanmedian(cube[(abs(v)>13)&(abs(v)<40)],axis=0)
    im=np.nanmean(cube[(v>=-9)&(v<6)],axis=0)-ref
    sx,sy=origin('south')
    x,y=xx-sx,yy-sy
    sn,cs=np.sin(np.pi/12),np.cos(np.pi/12)
    along=-x*sn-y*cs
    across=x*cs-y*sn
    rows=[]
    for idx in [0]:
        obj=centers('NE')[idx]
        dx,dy=xx-float(obj['x']),yy-float(obj['y'])
        m=np.hypot(dx,dy)<1.65
        d=ref[m]
        def err(p):
            ux,uy,width,h,bg=p
            return bg+h*np.exp(-.5*((dx[m]-ux)**2+(dy[m]-uy)**2)/width**2)-d
        p=least_squares(err,[0,0,.35,np.ptp(d),np.median(d)],bounds=([-.35,-.35,.15,0,-np.inf],[.35,.35,1.5,np.inf,np.inf]))
        rows.append(dict(j=j,bin=0,limit=1.65,center=np.hypot(*p.x[:2]),width=p.x[2]*2.355,height=p.x[3],scatter=np.std(p.fun)))
    for t in [3,5,7,9,11,13]:
        for limit in [2.5,3.25]:
            m=(abs(along-t)<1)&(abs(across)<limit)&(np.hypot(x+5.2,y+7.65)>1.2)
            rows.append(dict(j=j,bin=t,limit=limit,**fit(across[m],im[m])))
    return rows
if __name__=='__main__':
    with ThreadPoolExecutor(2) as p:rows=[t for g in p.map(one,range(4)) for t in g]
    save('widths.csv',rows)
    for i in [0,3,5,7,9,11,13]:
        q=[r for r in rows if r['bin']==i]
        print(i,*[np.round(np.percentile([r[k] for r in q],[0,50,100]),2) for k in ['center','width']])
