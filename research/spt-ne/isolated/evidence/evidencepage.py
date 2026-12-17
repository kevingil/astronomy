from loaddeep import *
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.patches import Circle
blue='#173349'
green='#006f6d'
red='#ab4227'
plt.rcParams.update({'font.size':9,'axes.edgecolor':'#9baeb9','axes.labelcolor':blue,'xtick.color':blue,'ytick.color':blue,'pdf.fonttype':42})
fig=plt.figure(figsize=(8.3,10.8),facecolor='white')
def txt(x,y,t,size=10,c=blue,b=False):
    fig.text(x,y,t,size=size,color=c,weight='bold' if b else 'normal',va='top',linespacing=1.4)
txt(.075,.954,'SPT NORTHEAST     /     TRIAL 379     •     ALSO FOUND AS 225',10,green,True)
txt(.075,.92,'The line repeats. The host remains uncertain.',20,blue,True)
txt(.075,.875,'ICRS  62.817010°, −48.316846°    •    7059.37 Å in air    •    Integrated flux ≈ 3.8 × 10⁻¹⁸ erg s⁻¹ cm⁻²',10)
txt(.075,.828,'01     Four weaker features favor the same location',13,green,True)
d=np.load('slices.npz')
for i,(k,title) in enumerate([('early','25 + 30 Oct 2025'),('late','31 Oct 2025'),('all','All four blocks')]):
    ax=fig.add_axes([.081+.286*i,.603,.201,.165])
    z=d[k+'spatial'].clip(-5,5).sum(0)
    im=ax.imshow(z,origin='lower',extent=(-1.3,1.3,-1.3,1.3),cmap='viridis',vmin=-4,vmax=11)
    ax.add_patch(Circle((0,0),.24,ec='white',fill=False,lw=1.2))
    ax.set(title=title,xticks=[-1,0,1],yticks=[-1,0,1],xlabel='West offset (″)')
    if i==0:ax.set_ylabel('North offset (″)')
    ax.title.set_color(blue)
cb=fig.colorbar(im,cax=fig.add_axes([.883,.608,.017,.155]),ticks=[-4,0,5,10])
cb.set_label('Summed score')
txt(.075,.553,'The maps omit the primary line. The circle marks its position. At the predicted velocity, only two of\n432 comparison sites score higher. Both lie in the neighboring gas complex. These ranks reuse the\nsearch data. They cannot establish that this knot is a separate galaxy.',10)
txt(.075,.478,'ESO combined cube     /     contrast relative to measured scatter at comparison positions',9,green,True)
txt(.075,.451,'[O III] 5007     11.62         [O III] 4959     2.77         Hβ     2.80         Hα     1.82         [O II]     2.96',10,blue,True)
txt(.075,.418,'02     A single Euclid exposure has flagged pixels at the target',13,green,True)
a=np.load('strips.npz')
for i,t in enumerate(read('strips.csv')[::3][::-1]):
    j=t['j']
    ax=fig.add_axes([.081+.286*i,.232,.201,.128])
    z=a[j+'0'][25:40,25:40]
    ax.imshow(z,origin='lower',cmap='gray',vmin=23,vmax=45,interpolation='nearest')
    y,x=np.where((a[j+'2'][25:40,25:40].astype(int)&0xffffff)!=0)
    ax.scatter(x,y,s=39,facecolors='none',edgecolors='#ff7542',linewidths=1)
    ax.add_patch(Circle((7+float(t['x']),7+float(t['y'])),2.5,ec='#3ad8df',fill=False))
    ax.set(xticks=[],yticks=[],title='Offset '+j+'  •  '+t['name'][:5])
    ax.title.set_color(blue)
txt(.075,.211,'Euclid VIS   /   7 September 2024   /   560.52 s each   /   native pixels   /   23–45 ADU display range',9,green,True)
txt(.075,.187,'Orange outlines mark flagged pixels. The cyan circle has a radius of 0.25″. In exposure 00 the central\npixel reaches 1,974 ADU against a local median of 33. Excluding that exposure leaves about 12 ± 7 nJy\nin a compact profile. No persistent counterpart is established across the 11 visit mosaics.',10)
txt(.075,.109,'HOLD     /     Conditional on [O III] 5007, z ≈ 0.40994 and luminosity distance ≈ 2.31 Gpc.',10,red,True)
txt(.075,.081,'The original three-companion test failed. Independent spectroscopy and resolved imaging are needed.\nData   ESO 116.28YT.001, Euclid Q1 observation 3607 and DR1.   Methods and caveats   evidence/README.md',8.6)
fig.savefig('followup.pdf')
