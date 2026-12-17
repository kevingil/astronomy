import track as tr
from track import *
oldgrid=tr.apertures
def setangle(angle):
    theta=np.deg2rad(angle-15)
    def new(x,y):
        a,b=np.cos(theta),np.sin(theta)
        return oldgrid(a*x-b*y,b*x+a*y)
    tr.apertures=new
def one_ratio(spec,ratio):
    def err(p):
        v,w,amp,c,m=p
        return amp*profile(v,w,ratio,'O2')+c+m*samples-spec
    best=None
    for initial in [-220,0]:
        t=least_squares(err,[initial,1.85,max(spec.max(),.1),np.median(spec),0],bounds=([-480,.85,0,-np.inf,-np.inf],[420,4,np.inf,np.inf,np.inf]))
        if best is None or t.cost<best.cost:best=t
    return best.x[:3]
def refit():
    rows=[]
    tr.names=['O2']
    data=np.load(cache/'track-data.npz')
    for angle in [15,10,20]:
        if angle!=15:
            setangle(angle)
            with ThreadPoolExecutor(2) as pool:out=list(pool.map(collect,range(4)))
        for group,ids in [('first',[0,1]),('later',[2,3])]:
            a=data['O2'+group] if angle==15 else np.nanmean([out[j]['O2'] for j in ids],axis=0)
            for i in range(6):
                for r in [.7,1.1,1.5]:
                    v,w,h=one_ratio(a[24*i],r)
                    rows.append(dict(angle=angle,group=group,bin=3+i*2,ratio=r,velocity=v,width=w,peak=h))
    save('robust.csv',rows)
def support():
    tr.lines['Hg']=4340.47
    tr.names=['Hg','O3b']
    setangle(15)
    with ThreadPoolExecutor(2) as pool:out=list(pool.map(collect,range(4)))
    data=np.load(cache/'track-data.npz')
    fits=read('profiles.csv')
    checks=[]
    for group,other,ids in [('first','later',[0,1]),('later','first',[2,3])]:
        for name in ['Hb','O3','Hg','O3b']:
            a=data[name+group] if name in ('Hb','O3') else np.nanmean([out[j][name] for j in ids],axis=0)
            for start in [0,3]:
                amps=[]
                for i in range(start,start+3):
                    velocity=float(next(r['velocity'] for r in fits if r['line']=='O2' and r['group']==other and r['bin']==str(3+2*i)))
                    g=profile(velocity,1.8,1,name)
                    W=np.linalg.pinv(np.stack([g,g**0,samples],axis=1))[0]
                    amps.append(a[i*24:(i+1)*24]@W)
                h=np.mean(amps,axis=0)
                checks.append(dict(stage=group,line=name,inner=3+2*start,target=h[0],rank=1+sum(h[1:]>h[0]),valid=np.isfinite(h).sum(),perbin=' '.join('%.3f'%q[0] for q in amps),angles=' '.join('%.3f'%q for q in h)))
    save('support.csv',checks)
if __name__=='__main__':
    refit()
    support()
