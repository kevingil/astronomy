"""Field-specific catalog and image checks, also usable on the early screen."""
import run
run.setup()
from search import base,cache,read,save,indices,names,catalog,np,reference,sys
from retrieve import fits,WCS
from scipy.ndimage import map_coordinates,gaussian_filter
from astropy.coordinates import SkyCoord
import matplotlib.pyplot as plt
from astropy import units as u

def match(rows):
    a=fits.getdata(cache.parent/'spt-ne/prior-tractorDR11')
    coords=SkyCoord(a['ra'],a['dec'],unit='deg')
    rr=SkyCoord([float(r['ra']) for r in rows],[float(r['dec']) for r in rows],unit='deg')
    idx,dist,_=rr.match_to_catalog_sky(coords)
    for t,i,d in zip(rows,idx,dist):
        t.update(dr11_id=a['objid'][i],dr11_sep=round(d.arcsec,3),
                 dr11_type=a['type'][i],dr11_mask=a['maskbits'][i])
    return rows

def draw(rows,blocks,dst):
    fig,axes=plt.subplots(len(rows),5,figsize=(11.5,2.5*len(rows)),squeeze=False)
    c,t=catalog()
    for ax,r in zip(axes,rows):
        j,i=int(r['j']),int(r['i'])
        y,x=np.mgrid[-4:4.01:.05,-4:4.01:.05]
        ra,dec=reference().all_pix2world(j+x/.4,i+y/.4,0)
        nearby=t.data[t.query_ball_point([j,i],10)]-[j,i]
        for axis,k in zip(ax[:2],['VIS','H']):
            a,h=fits.getdata(cache/f'SW-{k}.fits',header=True)
            u1,v=WCS(h).all_world2pix(ra,dec,0)
            d=map_coordinates(gaussian_filter(a,.75),[v,u1],order=1)
            axis.imshow(np.arcsinh(d/(.001 if k=='VIS' else .27)),origin='lower',cmap='gray',extent=(-4,4,-4,4),vmin=-1,vmax=4)
            axis.scatter(*(.4*nearby.T),marker='+',color='cyan',s=20)
            axis.set_title(f"{k}    #{r['id']}   z ≈ {r['z']}")
        for axis,n in zip(ax[2:],np.argsort([-float(r[k]) for k in names])[:3]):
            l=indices(float(r['z']))[n]
            z=sum(np.load(cache/f'grid-{q}-{4800+225*(l//180)}.npy',mmap_mode='r')[l%180] for q in range(blocks))/np.sqrt(blocks)
            d=map_coordinates(z,[i+y/.4,j+x/.4],order=1,cval=np.nan)
            axis.imshow(d,origin='lower',cmap='magma',extent=(-4,4,-4,4),vmin=-2,vmax=max(6,np.nanpercentile(d,99.5)))
            axis.set_title(f'{names[n]}    {4800+1.25*l:.2f} Å')
        for axis in ax:
            axis.add_patch(plt.Circle((0,0),.6,fill=False,color='lime',lw=.8))
            axis.set_xticks([-3,0,3])
            axis.set_yticks([-3,0,3])
    fig.tight_layout()
    fig.savefig(dst,dpi=100)
    plt.close(fig)

if __name__=='__main__':
    label=sys.argv[1]
    rows=match(read(base/f'{label}.csv'))
    save(base/f'{label}-legacy.csv',rows)
    for r in rows:
        if r['sign']=='1' and float(r['radius'])>22:
            print(*[r[k] for k in ['id','z','sep','dr11_sep','dr11_id']],r.get('repeated'))
    if len(sys.argv)>2:
        draw([rows[int(k)] for k in sys.argv[2:]],4 if label=='validation' else 2,base/f'{label}.png')
