from catalogue import *
import matplotlib.pyplot as plt
def fit():
    d=read('../../spt-ne/carbon/figure-matches.csv')
    p=np.array([[float(t[k]) for k in ['west','north','u','v','dx','dy']] for t in d])
    A=np.column_stack([p[:,:2],np.ones(len(p))])
    f=np.linalg.lstsq(A,p[:,2:4]+p[:,4:],rcond=None)[0]
    target=read('../../spt-ne/carbon/distance.csv')[0]
    q,h=fits.getdata(cache/'Q1.fits',header=True)
    w=WCS(h)
    x,y=w.all_world2pix(float(target['ra']),float(target['dec']),0)
    image=plt.imread('/tmp/astro-figure8.png')
    out=[]
    for t in read('../NE-positions.csv'):
        if t['id'] not in ['9','41','89','78','85','291','360']:continue
        u,v=w.all_world2pix(float(t['ra']),float(t['dec']),0)
        i,j=np.array([.1*(u-x),.1*(v-y),1])@f
        rgb=np.median(image[round(j)-2:round(j)+3,round(i)-2:round(i)+3,:3],axis=(0,1))
        out.append(dict(id=t['id'],u=i,v=j,red=rgb[0],green=rgb[1],blue=rgb[2]))
    save('figure.csv',out)
    fig,axs=plt.subplots(1,2,figsize=(9,5),layout='constrained')
    for ax in axs:
        ax.imshow(image)
        ax.set(xlim=(835,1180),ylim=(665,220))
        ax.set_axis_off()
    for t in out:
        axs[1].add_patch(plt.Circle((t['u'],t['v']),6.3,ec='#d02374',fc='none',lw=1.3))
        axs[1].text(t['u']+9,t['v'],str(t['id']),color='#c02664',fontsize=9)
    fig.savefig('/tmp/peak89-inspect.png',dpi=110)
if __name__=='__main__':fit()
