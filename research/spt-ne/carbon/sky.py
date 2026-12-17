"""Test the spatial concentration of the three features and the airglow residual."""
from profiles import *
from scipy.ndimage import gaussian_filter,map_coordinates
import matplotlib.pyplot as plt
q=read('results.csv')[95]
assert q['id']=='95'
x0,y0=int(q['x']),int(q['y'])
def get(lams):
    out={}
    for j in range(4):
        v,a,xy=uv.grid.load(j,min(uv.bands,key=lambda b:abs(lams[0]-b-112.5)))
        cx,cy=xy+[2*(x0-70),2*(y0-70)]
        y,x=np.mgrid[-35:35.1:.5,-35:35.1:.5]
        for l in lams:
            off=abs(v-l)
            line=np.nanmean(a[off<=1.9],axis=0)
            bg=np.nanmedian(a[(off>10)&(off<22)],axis=0)
            for tag,d in [('line',line-bg),('continuum',bg)]:
                m=map_coordinates(gaussian_filter(np.nan_to_num(d),1.6),[cy+y,cx+x],order=1)
                out.setdefault((l,tag),[]).append(m)
    return out
if __name__=='__main__':
    d={}
    for group in [[5577.5],[6101.25],[6981.25,6990.0]]:d.update(get(group))
    fig,axs=plt.subplots(2,5,figsize=(13,5.6),layout='constrained')
    rows=[]
    y,x=np.mgrid[-70:71,-70:71]*.1
    for col,(l,tag) in enumerate([(6981.25,'continuum')]+[(l,'line') for l in [5577.5,6101.25,6981.25,6990.]]):
        for row,stage in enumerate(['early','late']):
            m=np.mean(d[l,tag][2*row:2*row+2],axis=0)
            inside=np.hypot(x,y)<1.6
            sky=m[~inside]
            z=(m-np.median(sky))/mad(sky,scale='normal')
            i,j=np.unravel_index(np.argmax(np.where(inside,z,-np.inf)),z.shape)
            air=np.mean(d[5577.5,'line'][2*row:2*row+2],axis=0)
            rows.append(dict(stage=stage,kind=tag,wave=l,center=z[70,70],peak=z[i,j],west=x[i,j],north=y[i,j],corr=np.corrcoef(air.ravel(),m.ravel())[0,1],fraction=np.mean(sky>=m[70,70])))
            ax=axs[row,col]
            ax.imshow(np.arcsinh(z),origin='lower',cmap='RdBu_r',vmin=-3,vmax=3,extent=(-7.05,7.05,-7.05,7.05))
            ax.add_patch(plt.Circle((0,0),.62,fill=False,color='#f5b312',lw=1.7))
            if col==0:ax.set_ylabel(stage.capitalize()+'   North (″)')
            if row==0:ax.set_title(str(l)+' Å' if tag=='line' else 'Local continuum')
    fig.supxlabel('West (arcsec)')
    fig.savefig('sky.png',dpi=100)
    save('sky.csv',rows)
