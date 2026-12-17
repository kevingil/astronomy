from spatial import *
import matplotlib.pyplot as plt
def show():
    d=np.load(cache/'map89.npz')
    pos=locations()
    x,y=np.meshgrid(np.arange(-35,36)/10,np.arange(-35,56)/10)
    fig,axes=plt.subplots(3,3,figsize=(8,9),layout='constrained')
    rows=[]
    for r,s in enumerate([slice(0,2),slice(2,4),slice(0,4)]):
        for c,w in enumerate([d['w'],np.array([0,1.,0,0,0,0]),d['w']*np.array([0,0,1,1,1,1])]):
            w=w/w.sum()
            img=np.tensordot(w,d['images'][s].mean(axis=0),axes=1)
            ax=axes[r,c]
            a=gaussian_filter(img,2.5)-gaussian_filter(img,8)
            reg=(np.hypot(x,y)<3)&(y<2.3)
            noise=mad(a[reg],scale='normal')
            a=(a-np.median(a[reg]))/noise
            t=np.unravel_index(np.argmax(np.where(np.hypot(x,y)<.75,a,-np.inf)),a.shape)
            rows.append(dict(stage=['first','later','both'][r],band=['all','Ca','red'][c],x=x[t],y=y[t],peak=a[t],center=a[35,35],rank=(a[reg]>a[35,35]).mean()))
            ax.imshow(a,origin='lower',extent=(-3.55,3.55,-3.55,5.55),cmap='RdBu_r',vmin=-4,vmax=4)
            for i,(u,v) in zip(peaks,pos-pos[0]):
                if abs(u)>3.3:continue
                ax.add_patch(plt.Circle((u,v),.33,ec='black',fc='none',lw=1))
                if r==0 and c==0:ax.text(u+.3,v+.2,str(i),fontsize=8)
            ax.set(xlim=(-3.35,3.35),ylim=(-2.9,5.2),xticks=[-2,0,2],yticks=[-2,0,2,4])
            if r==0:ax.set_title(['All six intervals','Ca H and K region','Rest of red spectrum'][c])
            if c==0:ax.set_ylabel(['Early','Later','Combined'][r]+' · north (arcsec)')
            if r==2:ax.set_xlabel('West (arcsec)')
    fig.savefig('maps.png',dpi=100)
    save('maps.csv',rows)
if __name__=='__main__':show()
