from layers import *
from scipy.ndimage import gaussian_filter
def big(j):
    a,b,dir,prefix,off=field('NE')
    x,y=origin('south')
    yy,xx=np.mgrid[-28:8.1:.2,-15:15.1:.2]
    images=[]
    for name in ['O2','Hb','O3']:
        lam=lines[name]*1.431
        k=min(bands,key=lambda k:abs(k+112.5-lam))
        f=np.load(dir/f'{j}-{k}.npz')
        cube=f['flux']
        assert hashlib.sha256(cube.tobytes()).hexdigest()==read(dir/f'{j}-{k}.csv')[0]['science']
        w=WCS(fits.Header.fromstring(f['h'].item()))
        u0,v0=np.array(w.all_world2pix(a,b,0))-[float(off[j][c]) for c in ['dx','dy']]
        v=f['wave']-lam
        im=np.nanmean(cube[abs(v)<7],axis=0)-np.nanmedian(cube[(abs(v)>13)&(abs(v)<24)],axis=0)
        img=map_coordinates(im,[v0+(yy+y)/.2,u0+(xx+x)/.2],order=1)
        images.append(gaussian_filter(img,1.2))
    return np.array(images)
def draw():
    with ThreadPoolExecutor(2) as pool:d=np.array(list(pool.map(big,range(4))))
    fig,axs=plt.subplots(2,3,figsize=(10,8),layout='constrained')
    for row,m,label in zip(axs,[d[:2].mean(axis=0),d[2:].mean(axis=0)],['first','later']):
        for ax,img,name in zip(row,m,['[O II]','Hβ','[O III]']):
            s=mad(img.ravel(),nan_policy='omit',scale='normal')
            ax.imshow(np.arcsinh((img-np.nanmedian(img))/s),origin='lower',extent=(-15.1,15.1,-28.1,8.1),cmap='inferno',vmin=-1.5,vmax=4.5)
            ax.set(title=name+' · '+label,xlabel='West (″)')
            if ax==row[0]:ax.set_ylabel('North (″)')
    fig.savefig('wide.png',dpi=107)
if __name__=='__main__':draw()
