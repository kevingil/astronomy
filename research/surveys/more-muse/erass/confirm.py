"""Fit Ca H+K without using the SDSS template, compare quasar sightlines."""
from illustrate import *
from scipy.optimize import least_squares
def linepair(w,f,lines,guess,width,low,high,zrange,smin,smax):
    k=(w>low)&(w<high)&np.isfinite(f)
    l=w[k];y=f[k]
    center=(low+high)/2
    def resid(p):
        z,s,h1,h2,m,b=p
        g=np.exp(-.5*((l[:,None]-lines*(1+z))/s)**2)
        return b+m*(l-center)-g@[h1,h2]-y
    opt=least_squares(resid,[guess,width,.1,.1,0,np.median(y)],bounds=([guess-zrange,smin,0,0,-np.inf,-np.inf],[guess+zrange,smax,10,10,np.inf,np.inf]),loss='soft_l1',f_scale=.8*mad(y,scale='normal'))
    z,s,h1,h2,m,b=opt.x
    return dict(z=z,sigma_A=s,depth1=h1,depth2=h2,rms=np.std(opt.fun),bound=int(np.any(opt.active_mask)))
def run():
    d=np.genfromtxt('spectra.csv',delimiter=',',names=True)
    w=np.arange(4800,9300,1.25)
    rows=[]
    for col in ['south','wide_south','north','wide_north']:
        for name,ids in [('early',early),('late',late),('all',early+late)]+[(str(j),[j]) for j in range(6)]:
            a=np.array([np.interp(w,d['wave'][d['j']==j],d[col][d['j']==j]) for j in ids])
            a=np.average(a,axis=0,weights=[float(cubes.blocks[j]['t_exptime']) for j in ids])
            fit=linepair(w,a,np.array([3933.66,3968.47]),.77,7,6920,7060,.004,2,15)
            rows.append(dict(target=col,group=name,**fit))
    save('calcium.csv',rows)
    q=np.loadtxt('quasar-flux.csv',skiprows=1,delimiter=',')
    out=[]
    for i in [1,2]:
        for j,label in enumerate(['1','3','5','all']):
            f=q[:,i::2]
            y=f if j==3 else f[:,j:j+1]
            y=np.mean(y/np.median(y[(w>4950)&(w<4995)],axis=0),axis=1)
            fit=linepair(w,y,air(np.array([2796.354,2803.531])*1.777)/1.777,.777,1.6,4964,4985,.001,1,3)
            out.append(dict(image='AB'[i-1],group=label,**fit))
    save('magnesium.csv',out)
    z=rows[2]['z']
    save('distance.csv',[dict(z=z,model='Planck18',luminosity_Gpc=Planck18.luminosity_distance(z).to_value('Gpc'),angular_Gpc=Planck18.angular_diameter_distance(z).to_value('Gpc'),lookback_Gyr=Planck18.lookback_time(z).value,kpc_per_arcsec=Planck18.kpc_proper_per_arcmin(z).value/60)])
if __name__=='__main__':run()
