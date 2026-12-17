"""Verify the central-field predictions on the reserved MUSE observations."""
from central import *
targets=[('E',-.50,.15,0,['[S II] 6716','[S II] 6731']),('N',.55,1.60,190,['Hα','[N II]']),('S',.25,-2.55,-150,['Hα','[N II]']),('NW',1.35,2.1,200,['Hα','[N II]'])]
def aperture(a,b,d):
    c=np.hypot(X-a,Y-b)
    u=(c<.12)
    bg=(c>.2)&(c<.42)&(abs(radius-np.hypot(a,b))<.1)
    return d[:,u].mean(axis=1)-d[:,bg].mean(axis=1)
def channel(t,name,vel):
    dx,d=t[name]
    v=dx*299792.458/(lines[name]*(1+Z))
    chosen=abs(v-vel)<110
    return v,d,chosen,gaussian_filter(d[chosen].sum(axis=0),1)
def test(t,label):
    out=[]
    for key,a,b,vel,names in targets:
        for name in names:
            v,d,chosen,img=channel(t,name,vel)
            z=aperture(a,b,d)
            limit=abs(v-vel)<300
            peak=v[limit][z[limit].argmax()]
            r=np.hypot(X-a,Y-b)
            m=(maximum_filter(img,5)==img)
            dist=np.min(r[m])
            out.append(dict(id=key,stage=label,line=name,excess=z[chosen].sum(),peak=peak,dv=peak-vel,distance=dist))
    return out
def plot(first,later):
    fig,axs=plt.subplots(4,5,figsize=(12.4,10.3),layout='constrained')
    for row,(key,a,b,vel,names) in zip(axs,targets):
        base=hst(X+cx,Y+cy,.035)
        ax=row[0]
        for ax,(t,name) in zip(row,[(None,'Hubble F814W')]+[(t,n) for n in names for t in [first,later]]):
            img=base if t is None else channel(t,name,vel)[-1]
            u=.65 if key!='S' else .45
            ok=(abs(X-a)<=u)&(abs(Y-b)<=u)
            low,high=np.percentile(img[ok],[3,97])
            ax.imshow(img,vmin=low,vmax=high,origin='lower',extent=(-2.925,2.925,-2.925,2.925),cmap='magma')
            ax.set(xlim=(a-u,a+u),ylim=(b-u,b+u),title=name+('' if t is None else (' · first' if t is first else ' · later')))
            ax.add_patch(plt.Circle((a,b),.12,color='cyan',fill=False,lw=.85))
            if ax==row[0]:ax.set_ylabel(key+'   North (″)')
            if ax in axs[-1]:ax.set_xlabel('West (″)')
    fig.savefig('central-tests.png',dpi=100)
if __name__=='__main__':
    first=stack([0,2,3])
    rows=test(first,'first')
    for j in (4,5):rows+=test(stack([j]),str(j))
    later=stack([4,5])
    rows+=test(later,'later')
    save('central-tests.csv',rows)
    plot(first,later)
