from models import *
def widths(k):
    old=read('../../ab/muse/ne-knots.csv')
    def w(trial):
        return np.median([float(r['width']) for r in old if r['trial']==str(trial) and r['line']==('weak' if k=='Oa' else k)])
    return np.interp(t,[0,2.6],[w(226),w(224)])
def test():
    out=[]
    d=np.load('spectra.npz')
    for k in lines:
        w=d[k+'v']
        side=abs(w)>8
        Y=d[k]
        M=np.stack([w*0+1,w],axis=1)
        D=Y-Y[:,:,side]@np.linalg.pinv(M[side]).T@M.T
        W=w[~side]
        l=lines[k]
        rest=wave(l,(zlo+zhi)/2)
        a,b=[wave(l,z)-rest for z in (zlo,zhi)]
        for tag,I,J in [('early',[0,1],[2,3]),('late',[2,3],[0,1])]:
            tr=D[I].mean(axis=0)
            ts=D[J].mean(axis=0)
            std=np.std(tr[:,side],axis=1,ddof=2)
            std=std.clip(min=np.median(std)*.6)
            q,(m,A)=fitmodel(W,tr[:,~side],std,k,'free')
            new=[]
            for i,r in enumerate(tr[:,~side]):
                def g(mu,s):
                    return np.exp(-.5*((W-mu)/s)**2)
                def obj(p):
                    return p[0]*g(p[1],p[2])-r
                p=least_squares(obj,[A[i,0],A[i,1],q.x[0]],bounds=([0,a-1.5,.85],[np.inf,b+1.5,4]))
                new.append(p.x)
            vel=np.array(new)[:,1]
            use=t>=1.4
            u,v=np.polyfit(t[use],vel[use],1)
            for i,(amp,mu,s) in enumerate(new):
                test=ts[i,~side]
                def loss(f):return np.mean(((test-f)/std[i])**2)
                row=dict(line=k,train=tag,dist=t[i],mu=mu,sigma=s,velocity=(mu-a)/rest*c,amp=amp,linear=u*t[i]+v,single=loss(amp*g(mu,s)))
                for name,wd in [('interp',widths(k)[i]),('constant',q.x[0])]:
                    F=np.stack([g(u*t[i]+v,wd),g(b,wd)])
                    beta=nnls(F.T,tr[i,~side])[0]
                    row[name]=loss(beta@F)
                    row[name+'_red']=beta[1]
                out.append(row)
    return out
if __name__=='__main__':
    rows=test()
    save('flex.csv',rows)
    for k in ['O3','Ha','Hb','Oa']:
        for tag in ['early','late']:
            a=[t for t in rows if .6<=t['dist']<=2. and t['train']==tag and t['line']==k]
            print(k,tag,*(round(float(np.mean([t[c] for t in a])),2) for c in ['single','interp','constant']),sum(t['single']>t['constant'] for t in a))
