from layers import *
from scipy.ndimage import gaussian_filter
def display():
    fig,axes=plt.subplots(2,4,figsize=(13,7),layout='constrained')
    for row,tag,names in zip(axes,['disk','south'],[['Ha','N2','Hb','O3'],['O2','Hb','O3','Ne3']]):
        x,y=coords(tag)
        for ax,name in zip(row,names):
            m=gaussian_filter(np.mean(raw(tag,name)[:,3:14],axis=(0,1)),.85)
            s=mad(m[np.hypot(x,y)>4.8],scale='normal')
            ax.pcolormesh(x,y,np.arcsinh((m-np.median(m))/s),cmap='magma',vmin=-1.2,vmax=6.4)
            ax.set_title({'O2':'[O II]','O3':'[O III]','Hb':'Hβ','Ha':'Hα','N2':'[N II]','Ne3':'[Ne III]'}[name])
            ax.plot(0,0,'+',ms=8,color='cyan')
            ax.set_aspect('equal')
            if ax==row[0]:ax.set_ylabel('North (″)')
            if tag=='south':ax.set_xlabel('West (″)')
    fig.savefig('tracers.png',dpi=102)
if __name__=='__main__':display()
