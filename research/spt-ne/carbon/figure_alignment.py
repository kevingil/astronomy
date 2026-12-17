"""Match VIS maxima to the inverted intensity peaks of Euclid Q1 XXXIII Fig. 8a."""
from direct import *
from scipy.ndimage import gaussian_filter,maximum_filter
from scipy.spatial import cKDTree
from scipy.optimize import least_squares
p=plt.imread('/tmp/astro-figure8.png')[:,:,:3]
target=read('distance.csv')[0]
ra,dec=float(target['ra']),float(target['dec'])
q,h=uv.fits.getdata(uv.cache/'Q1.fits',header=True)
w=WCS(h)
x0,y0=w.all_world2pix(ra,dec,0)
def peaks(img,limit,window):
    i,j=np.where((img>limit)&(img==maximum_filter(img,window)))
    return np.column_stack([j,i])
# A high-pass filter separates compact objects from the broad inspection heatmap.
dark=1-np.mean(p,axis=2)
f=gaussian_filter(dark,1)-gaussian_filter(dark,6)
src=peaks(f,.095,10)
src=src[(src[:,0]>760)&(src[:,0]<1238)&(src[:,1]>208)&(src[:,1]<692)]
sky=peaks(gaussian_filter(q,1.3),.04,9)
sky=(sky-[x0,y0])*.1
sky=sky[(np.abs(sky[:,0]-9)<18)&(np.abs(sky[:,1]-11)<17)]
t=cKDTree(src)
model=np.array([[13.75,0,868.],[0,-13.15,601.]])
def project(a):
    return a@model[:,:2].T+model[:,2]
for radius in [13,10,8,6,5,4]:
    d,i=t.query(project(sky))
    use=(d<radius)&(np.linalg.norm(sky,axis=1)>3)
    def residual(v):
        return (sky[use]@v.reshape(2,3)[:,:2].T+v.reshape(2,3)[:,2]-src[i[use]]).ravel()
    model=least_squares(residual,model.ravel(),loss='soft_l1',f_scale=1).x.reshape(2,3)
    print(radius,use.sum(),np.median(d[use]),model)
d,i=t.query(project(sky))
use=(d<4)&(np.linalg.norm(sky,axis=1)>3)
rows=[dict(west=x,north=y,u=u,v=v,dx=dx,dy=dy,error=e) for (x,y),(u,v),(dx,dy),e in zip(sky[use],src[i[use]],project(sky[use])-src[i[use]],d[use])]
save('figure-matches.csv',rows)
rows=[]
for name,x,y in [('gas',0,0),('bright',.15,-.35),('ridge',2**.5,2**.5),('end',2.6/2**.5,2.6/2**.5)]:
    u,v=project(np.array([x,y]))
    j,k=round(u),round(v)
    rgb=np.median(p[k-2:k+3,j-2:j+3],axis=(0,1))
    rows.append(dict(feature=name,west=x,north=y,u=u,v=v,r=rgb[0],g=rgb[1],b=rgb[2]))
save('figure-targets.csv',rows)
print(rows)
