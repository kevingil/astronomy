from gmos import *
from scipy.spatial import cKDTree
from scipy.ndimage import map_coordinates,gaussian_filter,maximum_filter
from scipy.stats import median_abs_deviation as mad
import matplotlib.pyplot as plt
bpos=np.array(offset(62.80337538,-48.31696603))
def reference():
    d,h=fits.getdata(cache/'VIS.fits',header=True)
    w=WCS(h)
    f=gaussian_filter(d,1.2)-gaussian_filter(d,6)
    y,x=np.where((f==maximum_filter(f,7))&(f>12*mad(f.ravel(),scale='normal')))
    a,b=w.all_pix2world(x,y,0)
    return np.array([offset(u,v) for u,v in zip(a,b)])
def prepare(table):
    ref=reference()
    tree=cKDTree(ref)
    matches=[]
    rows=[]
    tiles=[]
    for t in table:
        key=t['name'].split('_')[0]
        objs=read(key+'-cat.csv')
        coords=np.array([offset(p['ra'],p['dec']) for p in objs])
        p=np.zeros(2)
        for radius in [1.05,.68,.47,.37]:
            dist,n=tree.query(coords+p)
            sel=(dist<radius)&(np.linalg.norm(coords,axis=1)>4)
            assert sel.sum()>4
            p=np.median(ref[n[sel]]-coords[sel],axis=0)
        dif=coords+p-ref[n]
        for j in np.where(sel)[0]:
            matches.append(dict(name=key,obj=objs[j]['NUMBER'],west=coords[j,0],north=coords[j,1],dx=dif[j,0],dy=dif[j,1]))
        scatter=np.median(np.linalg.norm(dif[sel],axis=1))
        f=np.load(cache/('242-'+t['name']+'.npz'))
        d=f['d']
        assert hashlib.sha256(d.tobytes()).hexdigest()==t['cut']
        w=WCS(fits.Header.fromstring(f['h'].item()))
        gy,gx=np.mgrid[-30:31,-30:31]*.08
        u,v=w.all_world2pix(ra-(gx-p[0])/(3600*math.cos(math.radians(dec))),dec+(gy-p[1])/3600,0)
        im=map_coordinates(np.nan_to_num(d),[v,u],order=3)
        tile=im-np.median(im[np.hypot(gx,gy)>2.1])
        pos=np.array([gx.ravel()[tile.argmax()],gy.ravel()[tile.argmax()]])
        j=np.argmin(np.linalg.norm(coords+p,axis=1))
        center=coords[j]+p
        rows.append(dict(name=key,band=t['band'],n=sel.sum(),scatter=scatter,west=p[0],north=p[1],detections=(np.linalg.norm(coords+p,axis=1)<1.5).sum(),id=objs[j]['NUMBER'],cat_foreground=np.linalg.norm(center),cat_background=np.linalg.norm(center-bpos),peak_w=pos[0],peak_n=pos[1],peak_foreground=np.linalg.norm(pos),peak_background=np.linalg.norm(pos-bpos)))
        print(key,t['band'],sel.sum(),np.round([scatter,*center,*pos],3))
        tiles.append(tile)
    save('astro.csv',matches)
    save('centers.csv',rows)
    return tiles
if __name__=='__main__':
    order={'g':0,'r':1,'i':2}
    ts=sorted(read('gmos.csv'),key=lambda t:(t['name'][:5],order[t['band']],t['name']))
    tiles=prepare(ts)
    fig,axs=plt.subplots(2,4,figsize=(10,5.3),layout='constrained')
    for ax,t,im in zip(axs.flatten(),ts,tiles):
        ax.imshow(np.arcsinh(im/(.12*im.max())),origin='lower',extent=(-2.44,2.44,-2.44,2.44),cmap='magma',vmin=-.5)
        for p,c in [((0,0),'cyan'),(bpos,'white')]:ax.add_patch(plt.Circle(p,.15,ec=c,fc='none',lw=1.1))
        ax.set_title(t['name'][1:9]+'   /   '+t['band'])
        ax.set(xticks=[-2,0,2],yticks=[-2,0,2])
    ax=axs[-1,-1]
    ax.set_axis_off()
    ax.text(.02,.8,'Gemini South  /  GMOS\n\nCyan   ·   peak 242\nWhite  ·   peak 236\n\nNorth up, east left\nOffsets in arcseconds\nIndividual intensity scales',va='top',transform=ax.transAxes,fontsize=10)
    fig.savefig('historic.png',dpi=100)
