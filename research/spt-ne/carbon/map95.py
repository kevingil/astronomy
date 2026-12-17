from find import *
import matplotlib.pyplot as plt
from collections import defaultdict
from scipy.ndimage import maximum_filter
from scipy.stats import median_abs_deviation as mad
def stack(first):
    lam=air(np.array([1906.683,1908.734,1666.15,1548.204,1550.781])*3.6627)
    channels=np.rint((lam-4800)/1.25).astype(int)
    images=np.zeros((5,141,141),dtype='f')
    for b in uv.bands:
        idx=(channels>=round((b-4800)/1.25))&(channels<round((b-4800)/1.25)+180)
        if not idx.any():continue
        for j in [first,first+1]:
            v,a,xy=uv.grid.load(j,b)
            k=np.rint((4800+1.25*channels[idx]-v[0])/1.25).astype(int)
            images[idx]+=uv.grid.filter_cube(a,xy)[k]/np.sqrt(2.)
    images=np.nan_to_num(images)
    m=np.array([(images[0]+images[1])/np.sqrt(2),images[2],(images[3]+images[4])/np.sqrt(2)])
    for r in m:r/=max(1,mad(r.ravel(),scale='normal'))
    return np.concatenate([m,m.sum(axis=0)[None]/np.sqrt(3)])
def candidates(m):
    out=[]
    for s in [1,-1]:
        c,o,v,h=s*m
        for y,x in np.argwhere((h>=4)&(h==maximum_filter(h,5))&(c>=3)):
            a,b=uv.w.all_pix2world(x,y,0)
            out.append(dict(sign=s,y=y,x=x,ra=float(a),dec=float(b),carbon=c[y,x],oxygen=o[y,x],civ=v[y,x],joint=h[y,x]))
    return out
if __name__=='__main__':
    m=stack(0)
    rows=candidates(m)
    if rows:save('locations.csv',rows)
    else:Path('locations.csv').write_text('sign,y,x,ra,dec,carbon,oxygen,civ,joint\n')
    n=stack(2)
    for r in rows:
        c,o,v,h=r['sign']*n[:,r['y'],r['x']]
        r.update(late_c=c,late_o=o,late_v=v,late_h=h,repeat=int(h>=4 and c>=3 and max(o,v)>=2))
    if rows:save('location-tests.csv',rows)
    else:Path('location-tests.csv').write_text(Path('locations.csv').read_text().strip()+',late_c,late_o,late_v,late_h,repeat\n')
    fig,axes=plt.subplots(2,4,figsize=(11.2,6.1),layout='constrained')
    for i,stage in enumerate([m,n]):
        for j,(a,t) in enumerate(zip(stage,['C III]','O III]','C IV','Combined'])):
            ax=axes[i,j]
            ax.imshow(np.arcsinh(a),origin='lower',extent=(-28.2,28.2,-28.2,28.2),cmap='RdBu_r',vmin=-2.6,vmax=2.6)
            if i==0:ax.set_title(t)
            if j==0:ax.set_ylabel(['Early','Late'][i]+'   North (″)')
            if Path.cwd().parent.name=='spt-ne':ax.add_patch(plt.Circle((-11.6,-2.4),2.2,fill=False,color='black',linewidth=1))
    fig.supxlabel('West (arcsec)')
    fig.savefig('locations.png',dpi=100)
