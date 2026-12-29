"""Register the grid positions and individual line maps against deeper imaging."""
from gather import *
sys.path.insert(0,"../lrd2")
from screen import w,search,make
from centers import centroid
from scipy.spatial import cKDTree
import matplotlib.pyplot as plt
from scipy.ndimage import map_coordinates,gaussian_filter
from scipy.stats import median_abs_deviation as mad
space=read('space.csv')
tree=cKDTree(w.all_world2pix([[float(t['ra']),float(t['dec'])] for t in space],0))
def match(cx,cy):
    dist,n=tree.query([cx,cy])
    q=space[n]
    return dict(arcsec=.4*dist,product=q['product'],label=q['label'])
def catalog_matches():
    rows=[]
    for file in ['trials','uv']:
        for t in read(file+'.csv'):
            if t['sign']!='1':continue
            rows.append(dict(search=file,id=t['id'],**match(int(t['j']),int(t['i']))))
    save('associations.csv',rows)
def centers():
    out=[]
    for group,file in [(early,'discover'),(late,'validate')]:
        d=np.nan_to_num(sum(make(j,read(file+'.csv')) for j in group)/np.sqrt(len(group)))
        for item,source in [('optical','tests'),('uv','uv-results')]:
            for t in read(source+'.csv'):
                if t['sign']!='1' or t['repeat']!='1':continue
                iy,ix=int(t['i']),int(t['j'])
                if item=='optical':
                    p=search.indices(float(t['z']))
                    lines=[(search.names[n],p[n]) for n in np.argsort([-float(t[k]) for k in search.names])[:3]]
                else:lines=[(key,int(t[key])) for key in 'kpr']
                for name,k in lines:
                    result=centroid(d[k],ix,iy)
                    if result is None:continue
                    cx,cy,s,h,bound=result
                    ra,dec=w.all_pix2world(cx,cy,0)
                    out.append(dict(search=item,id=t['id'],stage=file,line=name,wave=4800+1.25*k,ra=float(ra),dec=float(dec),width=s*.4,height=h,boundary=bound,edge=int(min(ix,iy,56-ix,56-iy)<3),**match(cx,cy)))
    if out:save('centers.csv',out)
def figure():
    rows=[t for t in read('tests.csv') if t['sign']==t['repeat']=='1']
    fig,axes=plt.subplots(1,2,figsize=(10,5),layout='constrained')
    yy,xx=np.mgrid[-13:13:.025,-13:13:.025]
    ra,dec=w.all_pix2world(xx/.4+28,yy/.4+28,0)
    for ax,rec in zip(axes,read('webb-images.csv')):
        z=np.load(dest/(rec['name']+'.npz'))
        u,v=WCS(fits.Header.fromstring(z['h'].item())).celestial.all_world2pix(ra,dec,0)
        m=map_coordinates(gaussian_filter(z['m'],.75),[v-float(z['y']),u-float(z['x'])],order=1)
        a=(m-np.median(m))/mad(m.ravel(),scale='normal')
        ax.imshow(np.arcsinh(a),extent=(-13,13,-13,13),origin='lower',vmin=-1.4,vmax=5.8,cmap='gray')
        for t in rows:
            x,y=.4*(int(t['j'])-28),.4*(int(t['i'])-28)
            ax.add_patch(plt.Circle((x,y),.65,color='#ffb632',fill=False))
            ax.text(x+(.9 if x<10 else -1.25),y+.65,t['id'],color='#ffb632',fontsize=10)
        ax.set_title(rec['name'].split('-')[-1].split('_')[0].upper())
        ax.set_xlabel('West (arcsec)')
    axes[0].set_ylabel('North (arcsec)')
    fig.savefig('field.png',dpi=120)
if __name__=='__main__':
    catalog_matches()
    if Path('tests.csv').exists():centers();figure()
