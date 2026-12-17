from selectpeaks import *
from cross import targets
import matplotlib.pyplot as plt
from matplotlib.patches import Circle
from matplotlib.lines import Line2D
from matplotlib.ticker import MultipleLocator
def report():
    plt.rcParams.update({'font.size':9,'font.family':'DejaVu Sans','pdf.fonttype':42})
    ink='#10263D'
    teal='#007674'
    muted='#4B6175'
    copper='#B94E26'
    fig=plt.figure(figsize=(8.5,11),facecolor='white')
    def text(x,y,s,size=10,bold=False,c=ink):
        fig.text(x,y,s,va='top',fontsize=size,color=c,fontweight='bold' if bold else 'normal',linespacing=1.45)
    def line(y):
        fig.add_artist(Line2D([.075,.925],[y,y],color='#BECED5',lw=.75,transform=fig.transFigure))
    text(.075,.956,'SPT J0411−4819    /    NORTHEAST FIELD                                     17 DEC 2026',10,True,teal)
    text(.075,.919,'Three earlier detections in the SPT field',19,True)
    text(.075,.874,'All three light peaks have entries in Euclid’s Q1 frame catalog. Peak 242 has a resolved core\nand a secure emission redshift. Discovery of a new object remains unconfirmed.',10.5)
    line(.814)
    text(.075,.795,'242    A compact galaxy in front of a brighter neighbor',14,True)
    text(.075,.761,'ICRS   62.803176°, −48.316786°      /      z ≈ 0.32047      /      Luminosity distance ≈ 1.73 Gpc',9.4,True,teal)
    m,w,_,_=image('NE')
    px,py=w.all_world2pix(*targets['242'],0)
    j,i=int(np.round(px)),int(np.round(py))
    bx,by=w.all_world2pix(*targets['236'],0)
    ax=fig.add_axes([.075,.497,.29,.224])
    d=m[i-19:i+14,j-18:j+15]
    ax.imshow(np.arcsinh((d-np.median(d))/np.std(d[:3])),origin='lower',cmap='magma')
    for x,y,name,xx,yy in [(px,py,'242',25,26),(bx,by,'236',4,6)]:
        x,y=x-j+18,y-i+19
        ax.add_patch(Circle((x,y),2.1,fc='none',ec='white',lw=1))
        ax.annotate(name,xy=(x,y),xytext=(xx,yy),color='white',weight='bold',ha='center',arrowprops=dict(arrowstyle='-',shrinkB=12,color='white'))
    ax.plot([20,30],[2,2],color='white',lw=1.6)
    ax.text(25,3,'1″',color='white',ha='center')
    ax.axis('off')
    ax=fig.add_axes([.461,.533,.444,.149])
    data=read('comparison.csv')
    z=sorted(float(t['delta']) for t in data)
    reg=read('registered.csv')
    g,i0=[np.median([float(t['corrected']) for t in reg if t['band']==f]) for f in 'gi']
    ax.scatter(z,np.arange(len(z)),s=17,fc='#7598AF',ec='none')
    ax.axvline(0,lw=.7,c=muted,alpha=.5)
    ax.axvline(g-i0,lw=1.6,c=copper)
    ax.set_xlim(-.145,.226)
    ax.text(.186,4,'Pair\n+0.196″',ha='right',weight='bold',color=copper)
    ax.set_ylabel('Comparison rank')
    ax.set_xlabel('Shift along the pair axis, g minus i (arcsec)')
    ax.xaxis.set_major_locator(MultipleLocator(.1))
    ax.spines[['top','right']].set_visible(False)
    ax.tick_params(labelsize=8)
    text(.432,.721,'A color shift toward peak 242',11,True,teal)
    text(.075,.479,'Euclid DR1 visible light. North is up.',8,False,muted)
    text(.432,.479,'NOIRLab Source Catalog DR2  •  19 exposures, 50 comparisons',8,False,muted)
    text(.075,.446,'Four VLT/MUSE observations separate the emission from 242 and the brighter galaxy at\nz ≈ 0.4240. The fitted core is about 1.05 × 0.75 kpc after correcting for image blur. The\nline ratios are consistent with star formation. The outer shape and rotation are uncertain.',10)
    text(.075,.372,'The final Euclid maps merge both peaks, but 12 earlier-stage stack catalogs separate them.\nEuclid Q1 frame 3607-00-1 lists sources 3648 and 3647 on detector 3-6.E, just 0.029″ and\n0.009″ from 242 and 236. The color shift supports the difference between the two sources.',10)
    line(.294)
    text(.075,.275,'84    A counterpart in the earlier frame',12,True)
    text(.075,.243,'Gas at z ≈ 0.41259 coincides with resolved light. Q1 entry 3659 lies 0.022″ away. A DR1 stack\nalso shows a source within 0.035″. Both detections carry a zero extraction flag.',9.6)
    text(.075,.188,'89    The distance remains open',12,True)
    text(.075,.157,'Q1 entry 2029 lies 0.012″ away. The stellar redshift fails to repeat consistently. The plume’s\nredshift near 0.431 cannot safely be assigned to this optical peak.',9.6)
    line(.104)
    text(.075,.089,'The Q1 entries are source detections, with blend or neighbor flags on 242, 236 and 89. They establish\nprevious detection. Whether the spectroscopic associations were previously reported remains open.',8.8,True,teal)
    text(.075,.045,'Distance uses Planck18. Core sizes are model estimates. The comparison was exploratory.',8,False,muted)
    fig.savefig('candidates.pdf')
if __name__=='__main__':report()
