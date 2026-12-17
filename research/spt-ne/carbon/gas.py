"""Measure line positions with free centroids and test additional UV lines."""
from direct import *
from fit import centroid,extract,fit
from scipy.stats import median_abs_deviation as mad
z0=2.6627
lines={'SiIV1394':1393.755,'SiIV1403':1402.77,'NIV1486':1486.5,'CIV1548':1548.204,'CIV1551':1550.781,'HeII1640':1640.42,'OIII1661':1660.81,'OIII1666':1666.15,'NIII1750':1749.67,'SiIII1883':1882.71,'SiIII1892':1892.03,'CIII1907':1906.683,'CIII1909':1908.734,'CII2326':2326.11,'NeIV2425':2424.83}
def pixel(v,j,xy,src):
    cx,cy=xy+[2*(int(q['x'])-70),2*(int(q['y'])-70)]
    x0,y0=round(cx),round(cy)
    f=src[:,y0-13:y0+14,x0-13:x0+14].astype(float)
    y,x=np.mgrid[-13:14,-13:14]
    return f,.2*(x+x0-cx),.2*(y+y0-cy)
def gas():
    out=[]
    data={}
    for name,l in lines.items():
        lam=air(l*(1+z0))
        tile=min(uv.bands,key=lambda b:abs(b+112.5-lam))
        for j in range(4):
            if (j,tile) not in data:
                v,a0,xy=uv.grid.load(j,tile)
                data[j,tile]=(v,*pixel(v,j,xy,a0))
            v,a0,x,y=data[j,tile]
            off=abs(v-lam)
            on=off<1.9
            local=(off>11)&(off<22)
            m=np.mean(a0[on],axis=0)-np.median(a0[local],axis=0)
            dx,dy,s,h,bg=centroid(m,x,y)
            f=extract(v,a0,x,y,.05,-.27)
            clean=f-np.median(f[local])
            g=lambda mu:np.exp(-.5*((v-mu)/1.2)**2)
            control=np.r_[-21:-10:1.25,11:22:1.25]
            def amp(l):return np.sum(clean*g(l))/np.sum(g(l)**2)
            sky=np.array([amp(lam+u) for u in control])
            rms=mad(sky,scale='normal')
            mu,sigma,F,snr=fit(v,f,lam)
            red=mu/l-1
            for _ in range(2):red=(1+red)*mu/air(l*(1+red))-1
            out.append(dict(line=name,block=j,predicted=lam,west=dx,north=dy,width=s,height=h,amplitude=amp(lam),scatter=rms,contrast=amp(lam)/rms,free_wave=mu,free_z=red,free_width=sigma))
    save('gas.csv',out)
if __name__=='__main__':gas()
