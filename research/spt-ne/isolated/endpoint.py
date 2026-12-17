from match318 import *
import q318light
def implications():
    rest={'O3':5006.84,'weak':4958.91,'Hb':4861.33,'Ha':6562.8,'O2b':3726.032,'O2r':3728.815,'Ne':3868.76,'N2':6583.45}
    data=read('q318-fit.csv')
    jobs={}
    for name in coords:
        c=float(next(t['center'] for t in data if t['id']==name and t['group']=='all' and t['model']=='single'))
        for primary,others in [('O3',['weak','Hb','Ha','O2r']),('Ha',['N2','Hb','O3']),('O2r',['O2b','Ne']),('O2b',['O2r','Ne']),('Hb',['O3','weak'])]:
            z=vacuum(c)/vacuum(rest[primary])-1
            for k in others:
                v=vacuum(rest[k])*(1+z);a=v
                for _ in range(3):a-=vacuum(a)-v
                if not 4815<a<9285 or 5770<a<6000:continue
                b=min(bands,key=lambda x:abs(x+112.5-a))
                jobs.setdefault(b,[]).append((name,primary,k,a,z))
    out=[]
    for b,group in jobs.items():
        values={key:[] for key in group}
        for j in range(4):
            w,d,p=load(j,b)
            for key in group:
                name,primary,k,a,z=key
                sel=abs(w-a)<13
                f=np.tensordot(specweights(w[sel],np.array([a]),1.3),d[sel],1)
                u,v=p+pos(*coords[name])/.2
                xx,yy=np.rint([u,v]).astype(int)
                y,x=np.mgrid[-7:8,-7:8]
                X,Y=(x+xx-u)*.2,(y+yy-v)*.2
                q=np.hypot(X,Y)<1.4
                A=np.stack([np.exp(-.5*(X**2+Y**2)/.35**2),X*0+1,X,Y])[:,q]
                coeff=np.linalg.pinv(A.T)[0]*2*np.pi*1.75**2
                i,l=np.mgrid[-10:11,-10:11]
                ok=(np.hypot(i,l)<=10)&(np.hypot(i,l)>1.8)
                U,V=xx+np.r_[0,i[ok]]*7,yy+np.r_[0,l[ok]]*7
                valid=(U>=7)&(V>=7)&(U<f.shape[1]-7)&(V<f.shape[0]-7)
                g=np.full(len(U),np.nan)
                g[valid]=f[V[valid,None]+y[q],U[valid,None]+x[q]]@coeff
                values[key].append(g)
        for (name,primary,k,a,z),V in values.items():
            row=dict(id=name,primary=primary,z=round(z,6),line=k,air=round(a,3))
            for label,sel in [('early',V[:2]),('late',V[2:]),('all',V)]:
                v=np.mean(sel,axis=0);sky=v[1:][np.isfinite(v[1:])]
                if len(sky)<=90 or not np.isfinite(v[0]):
                    print('missing',name,primary,k,label,len(sky),flush=True);row[label]='';continue
                row[label]=round((v[0]-np.median(sky))/mad(sky,scale='normal'),2)
            row.update(n=len(sky),flux=round(v[0],2))
            out.append(row)
    return out
if __name__=='__main__':
    a=implications();save('q318-other.csv',a)
    q318light.ras,q318light.decs=coords['186']
    f=[dict(t,id='186') for t in q318light.measure() if t['id']=='318']
    save('q186-light.csv',f)
    print(max(float(t['score']) for t in f))
