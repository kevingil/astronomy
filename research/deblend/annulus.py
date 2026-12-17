"""Quantify the ring-like appearance of the known foreground galaxy."""
from layers import *
from scipy.ndimage import gaussian_filter
from scipy.optimize import least_squares
def measure():
    x,y=coords('disk')
    r=np.hypot(x,y)
    theta=np.arctan2(x,y)
    v=np.arange(-10,10.01,1.25)
    rows=[]
    for j in range(4):
        for line in ['Ha','Hb','N2']:
            d=raw('disk',line)[j]
            m=gaussian_filter(d[abs(v)<=6.25].sum(axis=0),1)
            for k in range(12):
                sep=np.cos(theta-k*np.pi/6)>np.cos(np.pi/12)
                bins=np.arange(.6,3.8,.2)
                val=np.array([m[sep&(abs(r-b)<=.16)].mean() for b in bins])
                radius=bins[val.argmax()]
                use=sep&(abs(r-radius)<.3)
                s=d[:,use].mean(axis=1)
                def err(p):
                    a,b,c,h=p
                    return a*np.exp(-.5*((v-b)/c)**2)+h-s
                t=least_squares(err,[max(s.max(),1),0,1.5,0],bounds=([0,-5,.8,-np.inf],[np.inf,5,4,np.inf]))
                rows.append(dict(block=j,line=line,deg=30*k,r=radius,peak=val.max(),center=m[r<.35].mean(),velocity=t.x[1]*299792.458/(lines[line]*1.26225)))
    save('annulus.csv',rows)
if __name__=='__main__':measure()
