from host226 import *
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.patches import Circle
from scipy.ndimage import gaussian_filter
def data():
    a=np.load('visits.npz')
    deep=a['VIS']
    meta=next(t for t in read('visits.csv') if t['oid']=='VIS')
    vfield=np.load('maps.npz')
    more=np.load('more.npz')
    bands=['O3red','O3blue','Ha'+'red','fg','O2']
    fields=[np.mean([(vfield if k in bands[:3] else more)[f'{j}'+k] for j in range(4)],axis=0) for k in bands]
    return deep,meta,fields
if __name__=='__main__':
    deep,meta,fields=data()
    fig,axs=plt.subplots(2,4,figsize=(12,6),layout='constrained')
    for i,(ax,t) in enumerate(zip(axs.ravel(),['VIS','VIS 0.3','VIS 0.6','Red','Blue','Hα','fg','O2'])):
        if i<3:
            z=deep if i==0 else deep-gaussian_filter(deep,3*i)
            y,x=np.mgrid[-40:41,-40:41]
            x=.1*(x-float(meta['dx']));y=.1*(y-float(meta['dy']))
            lim=[.001,.035] if i==0 else [-.003,.004]
        else:
            z=fields[i-3]
            y,x=np.mgrid[-15:16,-20:16]*.2
            lim=[np.nanpercentile(z,5),np.nanpercentile(z,96)]
        ax.pcolormesh(x,y,z,cmap='magma',vmin=lim[0],vmax=lim[1],shading='nearest')
        ax.add_patch(Circle((u,v),.25,ec='cyan',fill=False))
        ax.plot(u-.4,v+.2,'+',color='lime')
        ax.set(xlim=(-2,2),ylim=(-2,2),title=t,aspect='equal')
    plt.savefig('/tmp/226science.jpg',dpi=85)
