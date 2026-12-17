from scan import *
from scipy.optimize import least_squares
def extract(job):
    j,k=job
    t=read('reg.csv')[j]
    for n in range(3):
        try:
            w,f,c,m=get(j,predict(k).mean(),22)
            break
        except Exception as e:
            print(j,k,repr(e)[:90],flush=True)
            if n==2:raise
    old=next(r for r in read(('late' if j else 'early')+'-input.csv') if int(r['j'])==j and r['k']==k)
    assert old['url']==m['url']
    m.update(line=k,same=int(m['sha']==old['sha']))
    candidates={'double':[9,10,17],'Ne':[17]}.get(k,[0,4])
    d={};targets=read('early.csv')
    for i in candidates:
        r=targets[i]
        x,y=c.all_world2pix(float(r['ra']),float(r['dec']),0)
        x+=float(t['sx']);y+=float(t['sy'])
        a,b=np.rint([x,y]).astype(int)
        yy,xx=np.mgrid[-10:11,-10:11]
        X=(xx+a-x)*.2;Y=(yy+b-y)*.2
        A=f[:,yy+b,xx+a].astype(float)
        if not np.isfinite(A).all():
            print('gap',j,k,i,round(np.isfinite(A).mean(),3),flush=True)
        good=np.isfinite(A).all(0)&(np.hypot(X,Y)<1.4)
        g=np.exp(-.5*(X*X+Y*Y)/.35**2)
        B=np.stack([g,g*0+1,X,Y])[:,good]
        S=A[:,good]@np.linalg.pinv(B.T)[0]*2*np.pi*(.35/.2)**2
        P=A[:,good]@B[0]/(B[0]@B[0])*2*np.pi*(.35/.2)**2
        names=['fixed']
        primary=predict(k,float(r['vel']))
        profiles=[np.exp(-.5*((w[:,None]-primary)/1.35)**2).mean(1)/(np.sqrt(2*np.pi)*1.35)]
        if len(primary)>1:
            profiles.extend([np.exp(-.5*((w-l)/1.35)**2)/(np.sqrt(2*np.pi)*1.35) for l in primary])
            names+=['first','last']
        pre=f'{i}-{j}-{k}-'
        for name,G in zip(names,profiles):
            u=w-primary.mean()
            L=np.stack([G,u*0+1,u])*(abs(u)<13.5)
            im=np.tensordot(np.linalg.pinv(L.T)[0],A,axes=1)
            d[pre+name]=im.astype('f')
        d[pre+'meta']=np.array([a-x,b-y,good.sum(),np.nanmax(A),np.nanmin(A)])
        d[pre+'spectra']=np.stack([w,S,P])
    print(j,k,m['same'],flush=True)
    return m,d
if __name__=='__main__':
    jobs=[(j,k) for k in lines for j in range(5)]
    with ThreadPoolExecutor(3) as pool:res=list(pool.map(extract,jobs))
    save('replay.csv',[t for t,q in res])
    np.savez_compressed('stamps.npz',**{k:v for t,q in res for k,v in q.items()})
