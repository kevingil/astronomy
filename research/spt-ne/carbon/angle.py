from direct import *
from controls import solve
from repeat95 import groups
from fit import extract
from scipy.ndimage import map_coordinates
angles=np.arange(0,360,5)
radii=np.array([1.6,2.,2.4])
center=read('distance.csv')[0]
a,b=float(center['ra']),float(center['dec'])
def get():
    pos=read('position.csv')
    out=[]
    for name,ls in groups:
        lam=air(np.array(ls)*3.6627)
        tile=min(uv.bands,key=lambda t:abs(t+112.5-np.mean(lam)))
        for j in range(4):
            v,d,xy=uv.grid.load(j,tile)
            x0,y0=uv.w.all_world2pix(a,b,0)
            cx,cy=xy+2*(np.array([x0,y0])-70)+np.array([float(pos[j][k]) for k in ['xshift','yshift']])/.2
            y,x=np.mgrid[-24:25,-24:25]
            ix,iy=x+round(cx),y+round(cy)
            u,w=(ix-cx)*.2,(iy-cy)*.2
            sel=abs(v-np.mean(lam))<=18
            f=d[sel][:,iy,ix]
            m=np.sum(solve(lam,v[sel],f.reshape(len(f),-1)),axis=0).reshape(x.shape)
            for r in radii:
                for phi in angles:
                    dx,dy=r*np.array([np.sin(np.deg2rad(phi)),np.cos(np.deg2rad(phi))])
                    val=extract(None,m[None],u,w,dx,dy)[0]
                    out.append(dict(line=name,block=j,radius=r,angle=phi,value=val))
    save('angular-flux.csv',out)
def stats():
    f=read('angular-flux.csv')
    ctrl=read('tail-scores.csv')
    out=[]
    for tag,ii in [('early',[0,1]),('late',[2,3]),('all',[0,1,2,3])]:
        values=[]
        for name,ls in groups:
            sky=np.array([[float(q['total']) for q in ctrl if q['line']==name and int(q['block'])==j and q['kind']=='sky'][1:] for j in ii])
            sky=np.nanmedian(sky,axis=0)
            arr=np.array([[float(q['value']) for q in f if q['line']==name and int(q['block'])==j] for j in ii]).reshape(len(ii),3,-1)
            diff=(np.median(arr,axis=0)-np.median(sky))/mad(sky,scale='normal')
            values.append(diff)
        for radius,d in [('2',np.array(values)[:,1]),('median',np.median(values,axis=1))]:
            comb=np.mean(d,axis=0)
            pair=np.mean(d[:2],axis=0)
            for i,phi in enumerate(angles):
                out.append(dict(stage=tag,radius=radius,angle=phi,carbon=d[0,i],oxygen=d[1,i],civ=d[2,i],combined=comb[i],rank=1+sum(comb>comb[i]),pair=pair[i],pair_rank=1+sum(pair>pair[i])))
    save('angles.csv',out)
def plot():
    rows=read('angles.csv')
    fig,ax=plt.subplots(1,3,figsize=(12,4),width_ratios=(1,1.06,1.06),layout='constrained')
    m,h=uv.fits.getdata(uv.cache/'VIS.fits',header=True)
    w=WCS(h)
    y,x=np.mgrid[-3.2:3.21:.025,-3.2:3.21:.025]
    u,v=w.all_world2pix(a-x/3600/np.cos(np.deg2rad(b)),b+y/3600,0)
    z=map_coordinates(m,[v,u],order=1)
    ax[0].imshow(np.arcsinh((z-.012)/.005),extent=(-3.2,3.2,-3.2,3.2),origin='lower',cmap='gray',vmin=-1.2,vmax=3.1)
    for r in [1.6,2.4]:ax[0].add_patch(plt.Circle((0,0),r,color='#e4ae45',fill=False,ls='--',lw=.8))
    ax[0].plot([0,2.6/np.sqrt(2)],[0,2.6/np.sqrt(2)],color='#e4ae45',ls=':',lw=1)
    for s in [0,np.sqrt(2)]:ax[0].add_patch(plt.Circle((s,s),.22,color='#1bb7da',fill=False))
    ax[0].set(xlabel='West (arcsec)',ylabel='North (arcsec)',title='Euclid VIS')
    for panel,key,title in zip(ax[1:],['2','median'],['Radius 2″','Median over three radii']):
        panel.axvline(45,color='#d19b34',ls='--',label='Optical ridge')
        panel.axhline(0,color='grey',lw=.5)
        for label,color in [('early','#066795'),('late','#b14a19')]:
            d=[float(t['combined']) for t in rows if t['stage']==label and t['radius']==key]
            panel.plot(angles,d,label=label.capitalize(),color=color,lw=1.6)
        panel.set(xlabel='Angle from north toward west (°)',title=title,xticks=np.arange(0,361,90),xlim=(0,360))
    ax[1].set_ylabel('Mean line contrast')
    ax[2].legend(frameon=False,fontsize=8)
    fig.savefig('angles.png',dpi=120)
if __name__=='__main__':
    if not Path('angular-flux.csv').exists():get()
    stats()
    plot()
