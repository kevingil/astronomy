from testcore import *
fig,axs=plt.subplots(1,4,figsize=(10.8,3.2),layout='constrained')
for t,pair,stage in [(stack([0,2,3]),axs[:2],'first'),(stack([4,5]),axs[2:],'later')]:
    for ax,name in zip(pair,['Hα','[N II]']):
        img=channel(t,name,190)[-1]
        region=np.hypot(X-.55,Y-1.60)<.32
        z=img-np.median(img[region])
        low,high=np.percentile(z[region],[1,99])
        ax.imshow(z,origin='lower',cmap='magma',vmin=low,vmax=high,extent=(-2.925,2.925,-2.925,2.925))
        ax.set(xlim=(.25,.85),ylim=(1.3,1.9),title=name+' · '+stage,xlabel='West (″)')
        ax.add_patch(plt.Circle((.55,1.60),.12,color='cyan',fill=False,lw=1.1))
axs[0].set_ylabel('North (″)')
fig.savefig('north.png',dpi=155)
