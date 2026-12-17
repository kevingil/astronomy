"""Measure both doublets separately at every repeat of the field template."""
from profiles import *
from scipy.stats import median_abs_deviation as mad
import matplotlib.pyplot as plt
from scipy.ndimage import map_coordinates
z=2.6627
groups=[('CIII',[1906.683,1908.734]),('OIII',[1666.15]),('CIV',[1548.204,1550.781])]
def get():
    rows=[r for r in read('location-tests.csv') if r['repeat']=='1']
    out=[]
    for key,ls in groups:
        lam=air(np.array(ls)*(1+z))
        b=min(uv.bands,key=lambda k:abs(k+112.5-np.mean(lam)))
        for j in range(4):
            v,d,xy=uv.grid.load(j,b)
            for r in rows:
                cx,cy=xy+[2*(int(r['x'])-70),2*(int(r['y'])-70)]
                ix,iy=round(cx),round(cy)
                y,x=np.mgrid[iy-10:iy+11,ix-10:ix+11]
                m=abs(v-np.mean(lam))<38
                f=extract(v[m],d[m,iy-10:iy+11,ix-10:ix+11],.2*(x-cx),.2*(y-cy),0,0)
                for u,h in zip(v[m],f):
                    out.append(dict(x=r['x'],y=r['y'],sign=r['sign'],group=key,block=j,wave=u,flux=h))
    if out:save('location-raw.csv',out)
def analyze():
    rows=[r for r in read('location-tests.csv') if r['repeat']=='1']
    if not rows:return
    data=read('location-raw.csv')
    results=[]
    fig,axes=plt.subplots(len(rows),3,figsize=(10,len(rows)*1.65),squeeze=False,layout='constrained')
    for idx,(r,axs) in enumerate(zip(rows,axes)):
        dist,n=uv.tree.query([int(r['x']),int(r['y'])])
        for ax,(label,ls) in zip(axs,groups):
            lam=air(np.array(ls)*(1+z))
            for tag,blocks,color in [('early',['0','1'],'#066795'),('late',['2','3'],'#b14a19')]:
                spectra=[]
                for j in blocks:
                    v,f=np.array([[float(t['wave']),float(t['flux'])] for t in data if all(t[k]==r[k] for k in ['x','y']) and t['group']==label and t['block']==j]).T
                    spectra.append(f)
                flux=np.mean(spectra,axis=0)*int(r['sign'])
                a=v-np.mean(lam)
                edge=abs(a)>11
                y=(flux-np.nanmedian(flux[edge]))/mad(flux[edge],scale='normal',nan_policy='omit')
                ax.step(a,y,where='mid',color=color,alpha=.8,lw=1)
                for line in lam:
                    g=np.exp(-.5*((v-line)/1.2)**2)
                    results.append(dict(x=r['x'],y=r['y'],sign=r['sign'],stage=tag,line=line,amplitude=np.sum(y*g)/np.sum(g*g),sep=.4*dist,catalog=uv.cat[n]['label']))
            for l in lam:ax.axvline(l-np.mean(lam),color='#555',ls=':',lw=1)
            ax.set_xlim(-18,18)
            ax.set_ylim(-4,11)
            if idx==0:ax.set_title(label)
            if label=='CIII':ax.set_ylabel(('+ ' if r['sign']=='1' else '− ')+r['x']+', '+r['y'])
    fig.supxlabel('Air wavelength relative to line group center (Å)')
    fig.savefig('location-spectra.png',dpi=110)
    save('location-lines.csv',results)
if __name__=='__main__':
    if not Path('location-raw.csv').exists():get()
    analyze()
