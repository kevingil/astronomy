from examine import *
import matplotlib.pyplot as plt
def show():
    fig,axs=plt.subplots(2,3,figsize=(9,6),layout='constrained')
    for axes,(idx,u,v) in zip(axs,areas()):
        for ax,band in zip(axes,['VIS','Y','H']):
            a,h=fits.getdata(cache/f'{band}.fits',header=True)
            x,y=WCS(h).all_world2pix(u,v,0)
            i,k=int(round(float(y))),int(round(float(x)))
            d=a[i-35:i+36,k-35:k+36]
            ax.imshow(np.arcsinh(d/mad(a.ravel(),scale='normal')),origin='lower',extent=(.1*(k-x-35.5),.1*(k-x+35.5),.1*(i-y-35.5),.1*(i-y+35.5)),vmin=-1.5,vmax=6.2,cmap='magma')
            for r in read('neighbors.csv'):
                if r['area']!=str(idx) or float(r['distance'])>3.45:continue
                x,y=float(r['west']),float(r['north'])
                if r['survey']=='DR11':ax.plot(x,y,'+',ms=9,mew=1.2,color='cyan')
                elif band=='VIS':ax.text(x+.08,y+.18,r['id'],color='white',size=8)
            ax.set_title(f'{band}   ·   trial {idx}')
    fig.savefig('twins.png',dpi=110)
if __name__=='__main__':show()
