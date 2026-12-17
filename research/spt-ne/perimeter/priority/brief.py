"""Make a two-page supplement and combine it with the source measurements."""
from joint import *
from matplotlib.backends.backend_pdf import PdfPages
import matplotlib.pyplot as plt
from pathlib import Path
from tempfile import TemporaryDirectory
ink,teal,muted,warm='#142e42','#006c67','#485d71','#af4222'
plt.rcParams.update({'pdf.fonttype':42,'font.size':9,'axes.spines.right':False,'axes.spines.top':False,'axes.edgecolor':'#bccad0','xtick.color':muted,'ytick.color':muted})
def text(x,y,s,size=10,c=ink,bold=False):
    f.text(x,y,s,fontsize=size,color=c,weight='bold' if bold else 'normal',va='top',linespacing=1.4)
def page(i,title,desc):
    global f
    f=plt.figure(figsize=(8.4,10.6))
    text(.067,.958,'SPT J0411−4819   /   NORTHEAST FIELD                                       FOLLOW-UP   /   PEAK 242',10,teal,True)
    text(.067,.905,title,20,ink,True)
    text(.067,.856,desc,10,muted)
    text(.067,.043,'SPT northeast   ·   62.803176°, −48.316786°   ·   Supporting measurements and archive checks',8,muted)
    text(.886,.043,f'S{i} / 2',8,teal,True)
def profile():
    page(1,'How much of the pair is resolved?',
         'Both models include the brighter galaxy at z ≈ 0.4240. The residuals show what remains after\nsubtracting the fitted light of both objects. A point source at 242 leaves excess light around the core.')
    ref=read('localpsf.csv')[0]
    d,m,_=model(ref,14,'exp',1,True)
    _,s,_=model(ref,14,'point',1,True)
    _,p,q=image()
    lim=np.max(np.abs(d-s)[15:30,15:30])
    for j,(title,a) in enumerate([('Euclid VIS',d),('Point residual',d-s),('Extended residual',d-m)]):
        ax=f.add_axes([.067+j*.298,.563,.268,.22])
        if j:ax.imshow(a,cmap='RdBu_r',vmin=-lim,vmax=lim,origin='lower')
        else:ax.imshow(np.arcsinh(a/8),cmap='magma',origin='lower')
        ax.set(xlim=(12.5,31.5),ylim=(12.5,31.5),xticks=[],yticks=[])
        ax.set_title(title,weight='bold',color=ink,fontsize=10)
        if not j:
            for pos,name in [(p,'242'),(q,'236')]:ax.text(pos[0]+24,pos[1]+23,name,color='white',weight='bold')
            ax.plot([14,19],[14,14],color='white',lw=2)
            ax.text(14,14.9,'0.5″',color='white')
    text(.067,.545,'Red shows excess light and blue shows overprediction on a common linear scale. North is up and\neast is left. The fit shown uses PSF 9348, a 1.4″ radius and a tilted sky background.',9.2,muted)
    text(.067,.482,'Residual power relative to one foreground point',12,ink,True)
    rows=read('joint.csv')
    vals=lambda k:np.array([float(t['sse']) for t in rows if t['kind']==k])
    ax=f.add_axes([.278,.318,.632,.128])
    for j,k in enumerate(['exp','gauss','pair','point','single']):
        v=vals(k)/vals('point')
        c=teal if j<2 else muted
        ax.plot([v.min(),v.max()],[j,j],lw=3,c=c,solid_capstyle='round')
        ax.scatter(np.median(v),j,c=c,s=25,zorder=4)
        ax.text(v.max()*1.09,j,'%.2f'%np.median(v),va='center',color=c)
    ax.set_xscale('log')
    ax.set(xlim=(.17,13),ylim=(-.5,4.5),yticks=range(5),yticklabels=['Exponential','Gaussian','Two points','One point','No foreground'],xticks=[.2,.5,1,2,5,10],xticklabels=['0.2','0.5','1','2','5','10'])
    ax.grid(axis='x',alpha=.22)
    text(.067,.278,'Dots give medians and bars span all 16 settings. Each used the same image. These ratios measure\nfit residuals without a complexity penalty. They carry no formal detection significance.',9.2,muted)
    text(.067,.218,'The half-light ellipse',12,teal,True)
    text(.067,.186,'Across the two extended profiles the projected semiaxes are 0.49–0.54 and 0.32–0.36 kpc.\nThe long axis points about 76° east of north. These model estimates describe the bright core.\nThe data leave the galaxy’s outer boundary and detailed type uncertain.',10)
    text(.067,.102,'In all ten MUSE maps, placing the emission at 242 leaves less than 35% of the squared residual\nof a source at 236, even allowing the two positions different shifts up to 0.12″ on the test grid.',9.6,teal,True)
def history():
    page(2,'How earlier surveys recorded the pair',
         'Gemini South shows a change in the location of the brightest light with filter. Each of the seven\nimage catalogs gives one detection within 1.5″ of the foreground peak.')
    ax=f.add_axes([.055,.421,.89,.39])
    ax.imshow(plt.imread('historic.png'))
    ax.set_axis_off()
    text(.067,.408,'In 2017 the g and i maxima differ by 0.71″, nearly parallel to the line joining the peaks. The median\nshift for 27 nearby comparison sources was 0.13″ and the largest was 0.34″. Different dates, seeing\nand color gradients can affect the maxima. The two peaks are clearest in Euclid VIS.',9.6,muted)
    text(.067,.320,'Published redshifts',12,ink,True)
    text(.067,.287,'The nearest of 54 SPT-GMOS redshifts lies 6.83″ away at z = 0.433097. The seven entries inside\nthe archived VizieR cone agree with the SIMBAD list. Euclid DR1 deep photometry gives two\npossible redshifts, 0.340 and 0.421, for a single entry centered near 236. These alternatives do\nnot identify a separate foreground source.',9.8)
    text(.067,.182,'Discovery priority is open',12,warm,True)
    text(.067,.149,'No separate identification of 242 emerged from the sources checked. Unindexed tables, papers\nand unpublished work remain possible. The SuperBIT data release was unavailable at MAST.\nThe additional MUSE pointing had no usable pixels at the pair. Four original blocks supply all\nthe spectroscopic evidence here.',9.7)
if __name__=='__main__':
    with TemporaryDirectory() as tmp:
        path=Path(tmp)/'supplement.pdf'
        with PdfPages(path) as pdf:
            for i,fn in enumerate([profile,history]):
                fn()
                pdf.savefig(f)
                f.savefig('/tmp/prior%d.png'%i,dpi=90)
                plt.close(f)
        subprocess.run(['pdfunite','../foreground.pdf',path,'evidence.pdf'],check=True)
