from central import *
def compare(ids):
    out=stack(ids)
    m=maps(out)
    fig,axs=plt.subplots(2,4,figsize=(12,6),layout='constrained')
    for ax,name in zip(axs.flat,['HST I','Hβ','[O III]','[O I]','Hα','[N II]','[S II] 6716','[S II] 6731']):
        z=hst(X+cx,Y+cy,.04) if name=='HST I' else m[name]
        a=gaussian_filter(z,1)-gaussian_filter(z,3)
        s=mad(a[(radius>.9)&(radius<1.4)],scale='normal')
        ax.imshow(np.arcsinh(a/s),origin='lower',extent=(-2.925,2.925,-2.925,2.925),cmap='RdBu_r',vmin=-4,vmax=4)
        ax.set(xlim=(-1.3,1.3),ylim=(-1.3,1.3),title=name)
        ax.add_patch(plt.Circle((0,0),.4,color='k',fill=False,lw=.5))
    fig.savefig('structure.png',dpi=90)
    for a,b in [(-.5,.15),(.2,-.4),(.55,1.6),(.25,-2.55),(1.35,2.1)]:
        print(a,b)
        c=np.hypot(X-a,Y-b)
        u=(c<.12)
        bg=(c>.2)&(c<.42)&(abs(radius-np.hypot(a,b))<.1)
        for name,(dx,d) in out.items():
            if name in ['[N II] 6548','[O III] 4959']:continue
            z=d[:,u].mean(axis=1)-d[:,bg].mean(axis=1)
            k=abs(dx)<6
            v=dx[k][np.argmax(z[k])]*3e5/(lines[name]*(1+Z))
            print(name,round(v),round(z[k].sum(),2),np.round(z[k],1))
if __name__=='__main__':compare([0,2,3])
