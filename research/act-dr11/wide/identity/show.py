from lines import *
import matplotlib.pyplot as plt
fig=plt.figure(figsize=(9,6),facecolor='#fcfbf8')
grid=fig.add_gridspec(2,4,left=.09,right=.96,top=.845,bottom=.15,height_ratios=[1,1.1],hspace=.54,wspace=.12)
fig.text(.09,.934,'ACT 192    /    A repeatable source with an uncertain redshift',weight='bold',size=15,color='#17334f')
fig.text(.09,.892,'Euclid imaging    •    The orange rings mark the same position in each band. White bars span 1 arcsecond.',size=9,color='#38556b')
d=np.load('small.npz')
for i,k in enumerate(['VIS','NIR_Y','NIR_J','NIR_H']):
    a=fig.add_subplot(grid[0,i])
    v=d[k+'-t']
    x,y=d[k+'-offt']
    Y,X=np.mgrid[-26:27,-26:27]
    q=(np.hypot(X-x,Y-y)<13)
    lo,hi=np.percentile(v[q],[3,99])
    a.imshow(v,origin='lower',cmap='gray',vmin=lo,vmax=hi,extent=[-2.65-x*.1,2.65-x*.1,-2.65-y*.1,2.65-y*.1])
    a.set(xlim=(-1.9,1.9),ylim=(-1.9,1.9),xticks=[],yticks=[])
    a.add_patch(plt.Circle((0,0),.35,fill=False,lw=1.25,color='#ff9922'))
    a.plot([-1.65,-.65],[-1.65,-1.65],color='white',lw=2)
    a.text(.05,.84,k.split('_')[-1],color='white',weight='bold',transform=a.transAxes,bbox=dict(facecolor='black',alpha=.6,pad=1))
d=np.load('../stamps.npz')
for i,(tag,J) in enumerate([('16 November 2025',[0]),('24 November 2025',[1,2,3,4])]):
    a=fig.add_subplot(grid[1,i*2:i*2+2])
    w,S,_,_=sumdata(d,17,'double',J)
    a.plot(w,S[0],color='#214b66',lw=1.4,drawstyle='steps-mid')
    a.set(xlim=(7985,8017),xticks=[7988,7994,8000,8006,8012],xlabel='Observed air wavelength (Å)')
    a.axhline(0,lw=.6,color='gray')
    a.axvspan(7990,7995,color='grey',alpha=.12)
    for v in positions('OII',8001.12842):a.axvline(v,color='#dc7218',ls='--',lw=1.2)
    a.set_title(tag,loc='left',fontsize=10,color='#17334f',weight='bold')
    a.tick_params(labelsize=8)
    if not i:a.set_ylabel('MUSE flux density¹',size=9)
    a.spines[['top','right']].set_visible(False)
fig.text(.09,.025,'¹ Units of 10⁻²⁰ erg s⁻¹ cm⁻² Å⁻¹. Dashed lines show [O II] at z = 1.14654. The shaded interval was tested separately.',size=8,color='#38556b')
fig.savefig('act192.pdf')
