from light import *
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.patches import Circle
blue='#173249';teal='#067870';red='#a74e1c'
plt.rcParams.update({'font.size':8.8,'axes.edgecolor':'#b7c4cb','xtick.color':blue,'ytick.color':blue,'pdf.fonttype':42})
fig=plt.figure(figsize=(8.3,10.8))
def text(x,y,t,n=10,color=blue,b=False):
    fig.text(x,y,t,size=n,va='top',color=color,weight='bold' if b else 'normal',linespacing=1.38)
text(.075,.956,'ACT J0414     /     WIDER FIELD     •     EUCLID VIS AND VLT MUSE',10,teal,True)
text(.075,.922,'A second emission peak near trial 200',20,blue,True)
text(.075,.88,'Two of 29 selected positions passed the two-night test. One recovers trial 200. The second, wide\ntrial 4, is 8.07″ away. Both show a line near 8566 Å. They could be related, but the images and\nspectra do not yet establish the nature of the second peak.',10)
text(.075,.802,'01    Wide trial 4    /    63.549936°, −46.208847°',12,teal,True)
d=np.load('foreground.npz')
for n,k in enumerate(['O3','weak']):
    ax=fig.add_axes([.132+.432*n,.609,.351,.143])
    for tag,J,col in [('16 Nov',[0],red),('24 Nov',[1,2,3,4],teal)]:
        A=[d[f'4-{j}-{k}'] for j in J]
        w=A[0][0]
        u=w[abs(w-predict(k).mean())<11]
        spec=np.mean([CubicSpline(r[0],r[2])(u) for r in A],axis=0)
        ax.plot(u,spec,lw=1.3,marker='.',ms=3,label=tag,color=col)
    ax.axvline(predict(k)[0],color=blue,alpha=.65,ls=':')
    ax.set(xlabel='Air wavelength (Å)',title=['[O III] 5007 candidate','Predicted [O III] 4959'][n])
    ax.ticklabel_format(useOffset=False,axis='x')
    if n==0:ax.set_ylabel('Flux density');ax.legend(frameon=False,fontsize=7.6)
text(.075,.554,'The strong line survives foreground subtraction on both nights. The weaker line changes with the\nbackground model. No separate optical peak appears at this position. A common redshift near\n0.71085 is plausible. A second lensed image and a distinct galaxy both remain unverified.',9.8)
text(.075,.477,'02    Trial 192    /    repeatable elongated light near a possible oxygen pair',12,teal,True)
for n,(tag,x,y,z) in enumerate(groups(17)):
    ax=fig.add_axes([.087+.29*n,.246,.222,.176])
    ax.pcolormesh(x,y,z,vmin=.005,vmax=.032,shading='nearest',rasterized=True,cmap='magma')
    ax.add_patch(Circle((.107,-.037),.32,ec='cyan',lw=1.15,fill=False))
    ax.set(xlim=(-1.4,1.4),ylim=(-1.4,1.4),aspect='equal',xlabel='West offset (″)',title=['Six visits','Five visits','Deep mosaic'][n])
    if n==0:ax.set_ylabel('North offset (″)')
text(.075,.201,'The circle marks the fitted doublet position. All 18 optical fits converge. The deep image gives\nwidths of about 0.43″ × 0.27″. A 5.72 ± 0.57 Å separation agrees with [O II] at z ≈ 1.1465.\nThe error is formal. No second transition independently verifies the distance.',9.8)
text(.075,.127,'No confirmed new object. A spectrum resolving another transition is the priority.',10,red,True)
text(.075,.095,'Spectra show local foreground subtraction in units of 10⁻²⁰ erg s⁻¹ cm⁻² Å⁻¹, November 2025.\nThe two visit groups share the VIS scale. The deep mosaic uses overlapping inputs. The observed dimensions\ninclude instrumental blur and possible gravitational lensing. Methods and sources are in wide/README.md.',8.5)
fig.savefig('wide.pdf',dpi=200)
