"""Compact review figure with registered positions and shared rest frame."""
from linefit import *
from light import coadd
from matplotlib.ticker import MaxNLocator
def display():
    from light import x,y,smooth,norm
    import matplotlib as mpl
    mpl.rcParams.update({'font.size':10,'axes.spines.top':False,'axes.spines.right':False,'axes.titlelocation':'left','axes.titleweight':'bold','axes.labelcolor':'#384756','text.color':'#162b40'})
    fig=plt.figure(figsize=(12,7.6),layout='constrained')
    gr=fig.add_gridspec(2,3,height_ratios=[1.08,1])
    origin=(-7.0125,7.0125)*2
    colors=['#134c80','#c75820']
    for n,(title,k,center) in enumerate([('Hubble  ·  F200LP',None,0),('MUSE  ·  [O III] at z ≈ 0.496',7488,7488.33),('MUSE  ·  [O II] near z ≈ 1.432',9065,9065)]):
        ax=fig.add_subplot(gr[0,n])
        if k:
            stack=[]
            for j in range(4):
                l,u,v,d=load(j,k)
                t=next(r for r in read('ties.csv') if int(r['j'])==j and r['band']=='f200lp' and r['area']=='local')
                mask=np.abs(l-center)
                line=np.nanmean(d[mask< (6 if k==9065 else 3.5)],axis=0)
                m=line-np.nanmedian(d[(mask>14)&(mask<35)],axis=0)
                im=map_coordinates(gaussian_filter(m,.92),[(y-float(t['dy'])-v[0,0])/.2,(x-float(t['dx'])-u[0,0])/.2],order=1,cval=np.nan)
                stack.append(norm(im))
            data=sum(stack)/2
        else:data=norm(smooth(coadd('f200lp'),1.7))
        ax.imshow(np.arcsinh(data),origin='lower',extent=origin,cmap='gray' if not k else 'magma',vmin=-1.65,vmax=3.7)
        for label,xx,yy,color in [('Trial 2',-.01,.08,'#18e1ce'),('2667',x2,y2,'#ffb747')]:
            ax.add_patch(plt.Circle((xx,yy),.28,fill=False,ec=color,lw=1.4))
            ax.text(xx,yy+.44,label,color=color,ha='center',weight='bold')
        ax.set(xlim=(-3.8,2.1),ylim=(-2.45,2.45),xlabel='West (arcsec)',title=title)
        if not n:ax.set_ylabel('North (arcsec)')
    for n,(k,line) in enumerate(keys[:3]):
        ax=fig.add_subplot(gr[1,n])
        for group,ids,col in [('Dec 2024',early,colors[0]),('Jan 2025',late,colors[1])]:
            ds=[]
            for j in ids:
                f=[r for r in read('lines.csv') if int(r['j'])==j and int(r['k'])==k]
                l=np.array([float(r['wave']) for r in f])
                g=np.array([float(r['flux'])-float(r['baseline']) for r in f])
                grid=np.arange(-15,15.1,1.25)
                ds.append(np.interp(grid+line*1.49562,l,g))
            ax.plot(grid,np.mean(ds,axis=0)*.01,lw=1.65,c=col,label=group)
        ax.axhline(0,c='.7',lw=.7);ax.axvline(0,c='.5',ls='--',lw=.9)
        ax.set(title=['[O III] 5007','[O III] 4959','Hβ 4861'][n],xlabel='Offset from z = 0.49562 (Å)',xlim=(-15,15))
        ax.yaxis.set_major_locator(MaxNLocator(5))
        if not n:
            ax.set_ylabel('Flux density (10⁻¹⁸ erg s⁻¹ cm⁻² Å⁻¹)')
            ax.legend(frameon=False,fontsize=9)
    fig.suptitle('Carousel Lens    /    A compact emitter beside the arc',fontsize=17,weight='bold')
    fig.savefig('evidence.png',dpi=115)
if __name__=='__main__':display()
