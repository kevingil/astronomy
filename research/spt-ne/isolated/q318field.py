from match318 import *
from scipy.signal import correlate
def field():
    Y,X=np.mgrid[-165:166,-165:166]
    y,x=np.mgrid[-7:8,-7:8]*.2
    r=np.hypot(x,y)
    mask=r<1.4
    P=np.stack([np.exp(-.5*(r/.35)**2),x*0+1,x,y])[:,mask]
    kern=np.zeros_like(x);kern[mask]=np.linalg.pinv(P.T)[0]*2*np.pi*1.75**2
    seq=[]
    for j in range(4):
        w,d,p=load(j,6825)
        q=abs(w-7025)<14
        v=specweights(w[q],np.array([7025.]),1.55)
        u=np.tensordot(v,d[q],1)
        a=correlate(np.nan_to_num(u),kern,mode='same')
        a[distance_transform_edt(np.isfinite(u))<8]=np.nan
        seq.append(map_coordinates(a,[Y+p[1],X+p[0]],order=1,cval=np.nan))
    rows=[]
    ok=np.all(np.isfinite(seq),axis=0)
    for tag,J in [('early',[0,1]),('late',[2,3]),('all',range(4))]:
        a=np.mean([seq[j] for j in J],axis=0)
        ctr=ok&(X%7==0)&(Y%7==0)
        for ra,dec in coords.values():
            u,v=pos(ra,dec)
            ctr&=np.hypot(X*.2-u,Y*.2-v)>1.6
        sky=a[ctr];m=np.median(sky);s=mad(sky,scale='normal')
        for k,(ra,dec) in coords.items():
            u,v=pos(ra,dec)
            i,l=np.rint(np.array([v,u])/.2).astype(int)+165
            f=a[i,l]
            rows.append(dict(id=k,group=tag,flux=round(f,2),median=round(m,2),scatter=round(s,2),contrast=round((f-m)/s,2),above=sum(sky>=f),negative=sum(sky<=2*m-f),n=len(sky)))
    return rows
if __name__=='__main__':save('q318-field.csv',field())
