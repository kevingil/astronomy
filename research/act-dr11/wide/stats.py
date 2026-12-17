from fit import *
def measure():
    fg=np.load('foreground.npz')
    rows=[]
    for i in (0,4):
        for k in ('O3','weak','Hb','O2'):
            for tag,J in [('early',[0]),('late',[1,2,3,4]),('all',range(5))]:
                keys=[f'{i}-{j}-{k}' for j in J]
                flux=np.mean([fg[key+'flux'] for key in keys],axis=0)
                sample=flux[1:][np.isfinite(flux[1:])]
                m=np.median(sample);s=mad(sample,scale='normal')
                data=[fg[key] for key in keys]
                w=data[0][0]
                w=w[abs(w-predict(k).mean())<16.]
                S=np.mean([CubicSpline(z[0],z[2])(w) for z in data],axis=0)
                t=spectral(w,S,predict(k))
                rows.append(dict(id=i,line=k,tag=tag,flux=flux[0],median=m,scatter=s,score=(flux[0]-m)/s,higher=np.sum(sample>=flux[0]),n=len(sample),**t))
    return rows
def spike():
    out=[]
    d=np.load('stamps.npz')
    for i in (9,10,17):
        for j in range(5):
            _,_,_,mx,mn=d[f'{i}-{j}-double-meta']
            w,s,p,z=get(d,i,'double',j)
            out.append(dict(id=i,j=j,maxpixel=mx,minpixel=mn,peak=max(p),low=min(p),dip=w[p.argmin()]))
    return out
if __name__=='__main__':
    save('subtracted.csv',measure());save('pixels.csv',spike())
