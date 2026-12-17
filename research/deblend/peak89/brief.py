"""One-page overview of the optical and spectroscopic tests."""
from spatial import *
import matplotlib.pyplot as plt
from matplotlib.ticker import MaxNLocator
plt.rcParams.update({'font.size':9,'axes.spines.right':False,'axes.spines.top':False,'axes.edgecolor':'#b4c6ca','xtick.color':'#355263','ytick.color':'#355263','pdf.fonttype':42})
ink='#132f41'
teal='#007569'
red='#ba452c'
f=plt.figure(figsize=(8.4,10.6))
def title(x,y,s,k=10,c=ink,bold=False):
    f.text(x,y,s,color=c,fontsize=k,fontweight='bold' if bold else 'normal',va='top',linespacing=1.45)
title(.065,.966,'SPT J0411−4819     /     NORTHEAST FIELD                                       EUCLID  +  MUSE',10,teal,True)
title(.062,.929,'Peak 89 on the southern plume',23,ink,True)
title(.065,.88,'62.814962°   −48.313324°    ·    ICRS search position    ·    Local ID 89',10)
title(.065,.842,'The optical source appears slightly extended. A stellar redshift near 0.431 is plausible.\nIts distance, identity as a separate object and discovery priority remain open.',11,ink,True)
m=fits.getdata(cache/'VIS.fits')
ax=f.add_axes([.067,.52,.33,.24])
d=m[438:503,374:439]
ax.imshow(np.arcsinh(d/.002),cmap='magma',origin='lower',extent=(-3.25,3.25,-3.25,3.25),vmin=-.5,vmax=4.8)
for i,(u,v) in zip(peaks,locations()-locations()[0]):
    if abs(u)>2.8 or abs(v)>2.8:continue
    if i not in (89,22,41):continue
    ax.text(u+.28,v+.28,str(i),color='white',weight='bold')
    ax.add_patch(plt.Circle((u,v),.32,fill=False,ec='cyan',lw=.9))
ax.plot([-2.8,-1.8],[-2.77]*2,color='white',lw=2)
ax.text(-2.3,-2.55,'1″',ha='center',color='white')
ax.set_axis_off()
ax.set_title('Euclid VIS     ·     north up, east left',fontsize=10,color=ink)
ax=f.add_axes([.495,.56,.421,.197])
for k,color,text0,off in [('width',red,'Peak 89',0),('maximum',ink,'Widest model injection',-.025),('control',teal,'Median star injection',.025)]:
    for i,r in enumerate([5,6,7]):
        a=next(t for t in read('imaging.csv') if t['band']=='VIS' and t['radius']==str(r))
        v=float(a[k]) if k!='maximum' else max(float(t[k]) for t in read('psf-test.csv') if t['radius']==str(r))
        ax.plot(r/10+off*.15,v,'o',color=color,ms=6,label=text0 if i==0 else None)
ax.set(xticks=[.5,.6,.7],xlim=(.47,.73),ylim=(.18,.252),xlabel='Fit radius (arcsec)',ylabel='Apparent width (arcsec)')
ax.grid(axis='y',color='#dce5e8')
ax.legend(loc='upper left',frameon=False,fontsize=8,handletextpad=.2)
ax.set_title('Circularized Gaussian FWHM',fontsize=10,color=ink)
title(.067,.498,'A smooth light profile fits better than a single point or a close pair for all four local optical models\nand three fit radii. The infrared widths are less decisive. The comparison positions overlap.',9.6)
title(.065,.427,'Does the spectrum identify the source?',14,ink,True)
ax=f.add_axes([.106,.244,.81,.14])
a=read('scan.csv')
for key,color,lw in [('early',teal,.85),('later','#bd5b37',.85),('both',ink,1.45)]:
    ax.plot([float(t['z']) for t in a],[float(t[key]) for t in a],color=color,lw=lw,label=key.capitalize())
ax.axvline(.4312,c=ink,ls=':',lw=.85)
ax.set(xlim=(.30,.60),ylim=(-4.8,5),xlabel='Stellar template redshift',ylabel='Relative score')
ax.text(.435,3.8,'0.4312',color=ink,fontsize=9,weight='bold')
ax.legend(loc='upper right',frameon=False,fontsize=8,ncol=3,handlelength=1.3,columnspacing=1)
title(.065,.186,'This narrower search subtracts two nearby galaxy templates. The initial broad search did not\nrepeat across observing groups. The blue and red intervals also favor different solutions. Scores\nare scaled by the spread over trial redshifts. They are not detection significances.',9.6)
title(.065,.108,'At z = 0.4312 the luminosity distance would be 2.45 Gpc (Planck18). The gas alone cannot\nestablish the distance to the compact light. The next test is independent, spatially resolved\nspectroscopy of the stellar absorption lines.',9.6,teal,True)
title(.065,.035,'Euclid DR1 deep tile 101284308   /   ESO MUSE 116.28YT   /   SDSS DR2 template 023   /   Exploratory follow-up',8)
f.savefig('peak89.pdf')
f.savefig('/tmp/peak89-brief.png',dpi=99)
