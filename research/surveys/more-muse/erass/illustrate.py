from stellar import *
from astropy.cosmology import Planck18
def plot():
    d=np.genfromtxt('spectra.csv',delimiter=',',names=True)
    q=np.genfromtxt('quasar-flux.csv',delimiter=',',names=True)
    z=.7697
    w=q['air']
    fig,axes=plt.subplots(3,2,figsize=(12,7.5),layout='constrained')
    for i,ax in enumerate(axes[:,0]):
        win=(w>6890)&(w<7110)
        if i==2:
            for key,c in [('A','#904085'),('B','#32887d')]:
                f=np.nanmean([q[j+key] for j in '135'],axis=0)
                ax.plot(w[win],gaussian_filter1d(f,1)[win]/np.nanmedian(f[win]),c=c,label='Quasar '+key)
        else:
            col=['south','north'][i]
            for ids,c,label in [(early,'#b65c2a','Earlier'),(late,'#255588','Later')]:
                a=np.array([np.interp(w,d['wave'][d['j']==j],d[col][d['j']==j]) for j in ids])
                a=np.average(a,axis=0,weights=[float(cubes.blocks[j]['t_exptime']) for j in ids])
                ax.plot(w[win],gaussian_filter1d(a,2)[win],c=c,label=label)
        for l in [3933.66,3968.47]:ax.axvline(l*(1+z),c='.2',linestyle='--',lw=.85)
        ax.set_title(['Brighter core · Ca K and H','Northern peak · same wavelengths','Known quasar images · normalized'][i])
        ax.legend(fontsize=8,ncol=2)
    for ax,(a,b,title,ls) in zip(axes[:,1],[(4870,5030,'Mg II at the putative lens redshift',air(np.array([2796.354,2803.531])*(1+z))),(5230,5450,'C IV and absorption in the quasar',[]),(6510,6730,'C III] in the quasar',[])]):
        keep=(w>a)&(w<b)
        for key,c in [('A','#904085'),('B','#32887d')]:
            f=np.nanmean([q[j+key] for j in '135'],axis=0)
            ax.plot(w[keep],f[keep]/np.nanmedian(f[keep]),c=c,label=key)
        for l in ls:ax.axvline(l,c='.2',linestyle='--',lw=.85)
        ax.set_title(title)
        ax.legend(ncol=2,fontsize=8)
    for ax in axes[-1]:ax.set_xlabel('Observed air wavelength (Å)')
    fig.savefig('spectra.png',dpi=117)
if __name__=='__main__':plot()
