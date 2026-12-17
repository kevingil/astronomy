from host226 import u,v
from line226 import *
extra=dict(O2=(3726.032,3728.815),Hg=(4340.47,),Ne=(3868.76,),N2=(6583.45,),fg=(6562.8,))
all_lines={k:(l,) for k,l in lines.items()}|extra
def run(item):
    j,k=item
    l=all_lines[k]
    fg=k=='fg'
    mid=.262 if fg else (zlo+zhi)/2
    center=wave(np.mean(l),mid)
    x,y,w,f=sample(j,center)
    if fg:
        a=(w>8276)&(w<8289)
        b=(abs(w-center)>9)&(abs(w-center)<16)
        return [],np.sum(f[a]-np.median(f[b],axis=0),axis=0)*1.25,x,y
    M=basis(w,l[0],1.3)
    if len(l)==2:M=(M+basis(w,l[1],1.3))*.5
    img=np.tensordot(np.linalg.pinv(M.T)[:2],f,axes=1)
    out=[]
    for sig in [.3,.35,.4]:
        r=np.hypot(x-u,y-v)
        use=r<1.4
        G=np.exp(-.5*(r/sig)**2)
        P=np.stack([G,x*0+1,x-u,y-v])[:,use]
        wt=np.linalg.pinv(P.T)[0]*2*np.pi*(sig/.2)**2
        spec=f[:,use]@wt
        fit=np.linalg.lstsq(M.T,spec,rcond=None)[0]
        noise=mad(spec-M.T@fit,scale='normal')*np.linalg.norm(np.linalg.pinv(M.T)[1])
        out.append(dict(j=j,line=k,sig=sig,red=fit[1],blue=fit[0],formal=noise,lam=wave(np.mean(l),zhi)))
    return out,img[1],x,y
if __name__=='__main__':
    jobs=[(j,k) for k in all_lines for j in range(4)]
    rows=[];images={}
    with ThreadPoolExecutor(2) as pool:
        for (j,k),(rs,img,x,y) in zip(jobs,pool.map(run,jobs)):
            rows+=rs
            if k in ('fg','O2'):
                yy,xx=np.mgrid[-15:16,-20:16]
                images[str(j)+k]=map_coordinates(img,[yy-y[0,0]*5,xx-x[0,0]*5],order=1).astype('f')
            if j==3:print(k,[round(t['red']) for t in rows if t['line']==k and t['sig']==.35],flush=True)
    save('gas.csv',rows)
    np.savez_compressed('more.npz',**images)
