from gas import *
def response(a,vel,x,y):
    on=(abs(vel)>=15)&(abs(vel)<=145)
    bg=(abs(vel)>600)&(abs(vel)<1500)
    if bg.sum()<8 or on.sum()<3:return
    keep=np.all(np.isfinite(a[on]),axis=0)
    r=np.hypot(x,y)
    if np.mean(keep[r<.17])<.9:return
    wt=np.exp(-.5*(r/.14)**2)*(r<.32)*keep
    cont=np.nanmean(a[bg],axis=0)
    centers=[]
    for sign in (-1,1):
        use=on&(sign*vel>0)
        if not use.any():return
        d=np.nanmean(a[use],axis=0)-cont
        b=np.nanmedian(d[(r>.36)&(r<.5)])
        m=np.nan_to_num(d-b)*wt
        if m.sum()<=0:return
        centers.append(np.array([(m*x).sum(),(m*y).sum()])/m.sum())
    return 1000*(centers[1]-centers[0])
if __name__=='__main__':
    rows=[]
    trials=[]
    fig,axes=plt.subplots(1,2,figsize=(8,4.4))
    for ax,phase in zip(axes,['early','late']):
        t=next(r for r in read('native.csv') if r['idx']=='4' and r['phase']==phase and r['line']=='OIII')
        g=next(r for r in read('gas.csv') if r['phase']==phase)
        p,h,a,w,v=load(4,phase)
        y,x=np.indices(a.shape[1:])
        x=(x-int(t['star_x']))*.1
        y=(y-int(t['star_y']))*.1
        l=rest[0]*(1+float(t['z']))
        cont=np.nanmedian(a[(abs(v/l-1)>.019)&(abs(v/l-1)<.045)],axis=0)
        psf,u0,v0,h0=fit(cont,x,y,0,0,.38,.105)
        dx,dy=float(g['west']),float(g['north'])
        x-=u0+dx
        y-=v0+dy
        template=shift(np.nan_to_num(cont)/h0,[10*dy,10*dx],order=3)
        template[np.hypot(x,y)>.5]=0
        vel=(v/l-1)*299792.458
        obs=response(a,vel,x,y)
        sig=float(t['width'])
        profile=np.exp(-.5*(vel/sig)**2)
        on=abs(vel)<145
        off=(abs(vel)>600)&(abs(vel)<1500)
        central=(np.hypot(x,y)<.2)
        m=np.nanmean(a[on],axis=0)-np.nanmean(a[off],axis=0)
        amp=np.nansum(m[central]*template[central])/np.sum(template[central]**2)/profile[on].mean()
        idx=np.argmin(abs(vel))
        for k in range(-120,121):
            if abs(k)<5:continue
            a0=idx+k*8
            if a0-36<0 or a0+36>=len(v):continue
            sl=slice(a0-36,a0+37)
            delta=vel[idx-36:idx+37]
            fake=a[sl]+amp*template[None]*np.exp(-.5*(delta[:,None,None]/sig)**2)
            vec=response(fake,delta,x,y)
            if vec is None:continue
            trials.append(dict(phase=phase,k=k,west=vec[0],north=vec[1],length=np.linalg.norm(vec)))
        subset=[q for q in trials if q['phase']==phase]
        lengths=np.array([q['length'] for q in subset])
        rows.append(dict(phase=phase,west=obs[0],north=obs[1],length=np.linalg.norm(obs),controls=len(lengths),
           larger=int(np.sum(lengths>=np.linalg.norm(obs))),p99=np.percentile(lengths,99)))
        ax.scatter([q['west'] for q in subset],[q['north'] for q in subset],s=10,alpha=.43,c='#236879')
        ax.plot([0,obs[0]],[0,obs[1]],c='#dc681a',lw=2)
        ax.plot(*obs,'o',color='#dc681a')
        ax.set(xlim=(-70,70),ylim=(-70,70),aspect='equal',title=phase.capitalize())
        ax.grid(alpha=.2)
    print(rows)
    save('velocity.csv',rows)
    save('velocity-controls.csv',trials)
    fig.supxlabel('Red minus blue centroid west (mas)')
    fig.supylabel('Red minus blue centroid north (mas)')
    fig.tight_layout()
    fig.savefig('velocity.png',dpi=118)
