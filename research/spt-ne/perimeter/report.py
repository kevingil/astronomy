from contrast import *
from matplotlib.backends.backend_pdf import PdfPages
import matplotlib.pyplot as plt
from matplotlib.patches import Circle
from matplotlib.ticker import MaxNLocator
ink='#142e42'
muted='#485d71'
warm='#af4222'
teal='#006c67'
plt.rcParams.update({'pdf.fonttype':42,'font.size':9,'axes.spines.right':False,'axes.spines.top':False,'axes.edgecolor':'#bccad0','xtick.color':muted,'ytick.color':muted})
def page(n):
    global f
    f=plt.figure(figsize=(8.4,10.6))
    text(.067,.958,'SPT J0411−4819   /   NORTHEAST FIELD                                       EUCLID VIS   +   VLT MUSE',10,teal,True)
    text(.067,.043,'DR1 deep tile 101284308    ·    ESO 116.28YT.001    ·    Four observing blocks on three dates    ·    Exploratory analysis',8,muted)
    text(.905,.043,f'{n} / 2',8,teal,True)
def text(x,y,s,size=10,c=ink,bold=False):
    f.text(x,y,s,fontsize=size,color=c,weight='bold' if bold else 'normal',va='top',linespacing=1.4)
def panel(x,title,img,extent):
    ax=f.add_axes([x,.548,.273,.22])
    ax.imshow(img,origin='lower',cmap='magma',extent=extent)
    for loc,color in [(A,'#66fff5'),(B,'white')]:
        ax.add_patch(Circle(loc,.18,ec=color,lw=1.1,fc='none'))
    ax.plot([-1.67,-.67],[-1.83]*2,c='white',lw=1.6)
    ax.text(-1.16,-1.7,'1″',color='white',ha='center')
    ax.set(xlim=(-1.95,1.05),ylim=(-2.1,.9))
    ax.set_axis_off()
    ax.set_title(title,color=ink,fontsize=10)
    return ax
def first():
    global A,B
    page(1)
    text(.065,.918,'Two galaxies, 0.80 arcseconds apart',22,ink,True)
    text(.067,.873,'The fainter peak lies in front of a brighter galaxy in the cluster field. Its measured\nredshift and optical extent are well supported. Discovery priority remains open.',11,ink,True)
    m,h,w,pp=image('VIS')
    t=read('results.csv')[0]
    x0,y0=w.all_world2pix(float(t['ra']),float(t['dec']),0)
    x,y=pp[0][:2]
    A,B=[((p[2]-x0)*.1,(p[3]-y0)*.1) for p in pp]
    block=m[y-25:y+26,x-25:x+26]
    lim=(.1*(x-x0-25.5),.1*(x-x0+25.5),.1*(y-y0-25.5),.1*(y-y0+25.5))
    ax=panel(.067,'Direct optical light',np.arcsinh(block/.014),lim)
    ax.text(*np.array(A)+[.15,.16],'242',color='#66fff5',weight='bold')
    ax.text(*np.array(B)+[.14,-.36],'236',color='white',weight='bold')
    d=np.load(cache/'perimeter-lines.npz')
    for u,k,s in [(.364,'OIII','[O III] 5007'),(.661,'Ha','Hα')]:
        panel(u,s,d['0-'+k+'-both'],[-2.75,2.75,-2.75,2.75])
    text(.067,.526,'North is up and east is left. Cyan marks foreground peak 242. White marks background peak 236.\nEach emission map combines all four blocks, with its own intensity scale. Numbers are local labels.',9.4,muted)
    text(.067,.462,'Foreground  ·  242',13,teal,True)
    text(.524,.462,'Background  ·  236',13,ink,True)
    text(.067,.427,'62.803176°,  −48.316786°  (ICRS)\nGas redshift ≈ 0.32047\nStellar template peak ≈ 0.3206',10)
    text(.524,.427,'62.803375°,  −48.316966°  (ICRS)\nStellar template peak ≈ 0.4240\nClosest peak to the catalog centers',10)
    text(.067,.339,'Where the lines fall',12,ink,True)
    text(.067,.308,'Five features in each observing group center 0.03″–0.09″ from the fainter peak and more\nthan 0.80″ from the brighter peak. The measured [O III] 5007 / 4959 ratios span 3.02–3.37\nin 0.6″ apertures, near the expected value of about three.',10)
    text(.067,.222,'What the image resolves',12,ink,True)
    text(.067,.19,'The foreground light has an apparent width of 0.288″ × 0.243″ in the reference optical fit.\nThe stellar reference is 0.187″. A Gaussian size estimate after removing that blur is about\n1.05 × 0.75 kpc. These are full widths at half maximum. The outer shape is uncertain.',10)
    text(.067,.099,'At z = 0.32047, Planck18 gives a luminosity distance of 1.73 Gpc and a lookback time\nof 3.72 billion years. The distance is inferred from redshift.',10,teal,True)
def second():
    page(2)
    text(.065,.918,'How the two signals separate',22,ink,True)
    text(.067,.866,'Stellar absorption after jointly fitting the two optical peaks',11,ink,True)
    data=read('stellar-scan.csv')
    for i,(label,c) in enumerate([('front',teal),('back',warm)]):
        ax=f.add_axes([.116,.695-.156*i,.785,.123])
        for key,alpha in [('Early',.55),('Late',1)]:
            ax.plot([float(t['z']) for t in data],[float(t[label+key]) for t in data],color=c,lw=1.15,alpha=alpha,ls='--' if key=='Early' else '-',label=key)
        ax.set(xlim=(.29,.45),ylim=(-4,8 if i==0 else 14),ylabel='Score')
        ax.axvline([.3206,.424][i],color=c,lw=.65,ls=':')
        ax.text(.30 if i==0 else .05,.85,['242   /   z ≈ 0.3206','236   /   z ≈ 0.4240'][i],transform=ax.transAxes,color=c,weight='bold')
        if i==0:
            ax.legend(frameon=False,ncol=2,loc='upper right')
            ax.tick_params(labelbottom=False)
        else:ax.set_xlabel('Template redshift')
    text(.067,.475,'The dashed and solid curves use different exposures. Scores show the match to SDSS 024\nrelative to the spread across redshifts from 0.1 to 0.8. Emission lines were masked. The\nforeground fit retains some light from the brighter peak. Template 023 can favor that peak.\nThe gas lines give the most precise redshift for 242.',9.8,muted)
    text(.067,.364,'Four individual measurements',12,ink,True)
    rows=read('native.csv')
    for i,(name,k) in enumerate([('Block','j'),('[O II]','OII'),('Hβ','Hb'),('[O III] 4959','weak'),('[O III] 5007','OIII'),('Hα','Ha')]):
        x=.067+.149*i
        text(x,.328,name,9,teal,True)
        for j in range(4):
            v=str(4468235+j*3) if i==0 else '%.6f'%float(next(t['z'] for t in rows if t['line']==k and t['ap']=='0.6' and t['j']==str(j)))
            text(x,.304-j*.021,v,9.3)
    text(.067,.208,'Air wavelengths, 0.6″ radius. Extra digits show repeatability. They omit calibration uncertainty.',8.8,muted)
    text(.067,.169,'What remains open',12,ink,True)
    text(.067,.137,'The earlier internal grid recorded the emission at trial 17. The optical catalogs checked place\na single center near 236. CatWISE has a source about 0.47″ from each peak. No earlier separate\nidentification of 242 was established. Incomplete catalog and literature coverage limits priority.',9.6)
if __name__=='__main__':
    with PdfPages('foreground.pdf') as pdf:
        for i,fn in enumerate([first,second]):
            fn()
            pdf.savefig(f)
            f.savefig('/tmp/foreground%d.png'%i,dpi=89)
            plt.close(f)
