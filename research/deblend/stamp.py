from knots import *
from morph import fit_stamp,widths
import matplotlib.pyplot as plt
def show():
    fig,axs=plt.subplots(2,3,figsize=(9,6),layout='constrained')
    rows=[]
    for band,axes in zip(['VIS','H'],axs):
        m,h=fits.getdata(cache/(band+'.fits'),header=True)
        w=WCS(h)
        for ax,k in zip(axes,[78,89,41]):
            q=centers('NE')[k]
            j,i=np.rint(w.all_world2pix(float(q['ra']),float(q['dec']),0)).astype(int)
            for r in [5,7,9]:
                for deg in [1,2]:
                    p,g,b,c,a=fit_stamp(m,i,j,r,deg)
                    maj,minor=widths(p)
                    rows.append(dict(band=band,id=k,radius=r,degree=deg,major=maj,minor=minor,offset=np.hypot(*p[:2])*.1,flux=g.sum()*10**((31.4-h['MAGZERO'])/2.5)))
            z=m[i-12:i+13,j-12:j+13]
            ax.imshow(np.arcsinh((z-np.median(z))/mad(z.ravel(),scale='normal')),origin='lower',extent=(-1.25,1.25,-1.25,1.25),cmap='magma',vmin=-1.8,vmax=4.5)
            ax.add_patch(plt.Circle((0,0),.32,color='cyan',lw=.8,fill=False))
            ax.set_title(f'{band} · {k}')
    save('stamps.csv',rows)
    fig.savefig('stamps.png',dpi=95)
if __name__=='__main__':show()
