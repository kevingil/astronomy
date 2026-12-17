"""Plot catalog segmentation and the line ratios for the foreground galaxy."""
from labels import *
import matplotlib.pyplot as plt
from matplotlib.colors import ListedColormap
from matplotlib.patches import Circle
from tempfile import TemporaryDirectory
ink,teal,muted,warm='#142e42','#006c67','#485d71','#af4222'
plt.rcParams.update({'pdf.fonttype':42,'font.size':9,'axes.spines.right':False,'axes.spines.top':False,'axes.edgecolor':'#bccad0','xtick.color':muted,'ytick.color':muted})
def text(x,y,s,size=10,c=ink,bold=False):
    f.text(x,y,s,fontsize=size,color=c,weight='bold' if bold else 'normal',va='top',linespacing=1.35)
def render():
    global f
    f=plt.figure(figsize=(8.4,10.6))
    text(.066,.959,'SPT J0411−4819   /   PEAK 242                                             EUCLID   +   VLT MUSE',10,teal,True)
    text(.066,.909,'Two distances behind one catalog entry',19,ink,True)
    text(.066,.861,'The same segment contains both peaks in all 13 Euclid maps examined. The foreground gas has\nline ratios consistent with star formation. No earlier separate identification emerged in this search.',9.9,muted)
    seg,h=fits.getdata('seg-16553.fits',header=True)
    vis,h2=fits.getdata(cache/'VIS.fits',header=True)
    for j,(img,header,title) in enumerate([(vis,h2,'Visible light'),(seg,h,'Euclid segment labels')]):
        w=WCS(header)
        pos=w.all_world2pix([[ra,dec],bg],0)
        x,y=np.rint(pos.mean(axis=0)).astype(int)
        cut=img[y-28:y+29,x-28:x+29]
        ax=f.add_axes([.066+j*.296,.56,.274,.232])
        if j:
            shown=np.where(cut==101284308016352,2,np.where(cut>0,1,0))
            ax.imshow(shown,cmap=ListedColormap(['#f1f6f5','#abc7cd','#135465']),vmin=0,vmax=2,origin='lower')
        else:ax.imshow(np.arcsinh(cut/.014),cmap='magma',origin='lower')
        ax.set(xticks=[],yticks=[],title=title)
        for center,col in zip(pos-[x,y]+28,['cyan','white']):
            ax.add_patch(Circle(center,1.9,ec=col,fc='none',lw=1.15))
        ax.plot([3,13],[4,4],lw=2,c=ink if j else 'white')
        ax.text(3,6,'1″',fontsize=8,color=ink if j else 'white')
    text(.667,.766,'Foreground  ·  242',10.5,teal,True)
    text(.667,.735,'Cyan circle, z ≈ 0.32047\nLuminosity distance 1.73 Gpc',9.1)
    text(.667,.667,'Background  ·  236',10.5,ink,True)
    text(.667,.635,'White circle, z ≈ 0.4240\nPeak separation 0.804″',9.1)
    text(.066,.543,'Dark teal covers the 2,232 pixels assigned to the blended source. North is up and east is left.\nThe ten individual deep visits and three survey products share some observations.',9.2,muted)
    text(.066,.481,'What lights up the gas?',12,teal,True)
    ax=f.add_axes([.141,.235,.375,.196])
    x=np.linspace(-1.38,-.38,101)
    for a,b,style,col,label in [(.05,1.3,'-',teal,'Kauffmann 2003'),(.47,1.19,'--',muted,'Kewley 2001')]:
        ax.plot(x,.61/(x-a)+b,style,color=col,label=label,lw=1.5)
    data=read('ratios.csv')
    for ap,m in [('0.6','o'),('1.2','^')]:
        q=[t for t in data if t['ap']==ap]
        ax.scatter([float(t['log_n2']) for t in q],[float(t['log_o3']) for t in q],s=20,c=warm,alpha=.8,marker=m)
    ax.set(xlim=(-1.32,-.42),ylim=(.16,.98),xlabel='log₁₀ ([N II] 6583 / Hα)',ylabel='log₁₀ ([O III] 5007 / Hβ)')
    ax.legend(loc='lower left',frameon=False,fontsize=8)
    text(.56,.435,'All 24 measurements fall below both\nstandard diagnostic curves, where\nstar-forming galaxies typically lie.\nCircles use 0.6″ apertures and triangles\nuse 1.2″. Each block was fitted three\nways. The points share data.',9.45)
    text(.56,.311,'[N II] peaks 0.02–0.13″ from 242 and\nover 0.82″ from 236. Mixed ionization,\nstellar absorption and uncertainties in\nthe sky subtraction remain possible.',9.4,muted)
    text(.066,.151,'What remains uncertain',11.5,warm,True)
    text(.066,.121,'The velocity difference along the long axis changed sign. A rotating disk is unconfirmed. Earlier\nmorphology models scored the blended light for merger signatures. They did not assign separate\ndistances. The catalog checks establish how Euclid grouped the light, while discovery priority stays open.',9.3)
    text(.066,.037,'ICRS   62.803176°, −48.316786°     ·     Deep segment 101284308016352     ·     ESO 116.28YT.001',8,teal,True)
    f.savefig('update.pdf')
    f.savefig('/tmp/peak242-update.png',dpi=85)
    plt.close(f)
if __name__=='__main__':render()
