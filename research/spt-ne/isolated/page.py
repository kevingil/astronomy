from companions import *
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
from matplotlib.patches import Circle
def page():
    plt.rcParams.update({'font.size':9,'font.family':'DejaVu Sans','pdf.fonttype':42})
    fig=plt.figure(figsize=(8.5,11))
    ink='#0B233B'; muted='#3E536B'; teal='#006E6A'; brown='#AD4028'
    def label(x,y,s,size=10,b=False,c=ink):
        fig.text(x,y,s,fontsize=size,weight='bold' if b else 'normal',ha='left',va='top',color=c,linespacing=1.42)
    def line(y):
        fig.add_artist(Line2D([.07,.93],[y,y],lw=.7,transform=fig.transFigure,color='#BDCBD3'))
    label(.07,.953,'SPT J0411−4819     /     NORTHEAST      •      MUSE  379                                      17 DEC 2026',9,True,teal)
    label(.07,.918,'A compact source of emission at 7059 Å',20,True)
    label(.07,.874,'Four VLT observations show a narrow line at the same position. Its distance remains open.\nThe feature could be a knot of gas associated with a nearby galaxy.',10.5)
    label(.07,.818,'ICRS    62.817010°, −48.316846°     /     Approximate line center     /     Earlier internal trial 225',9.2,True,teal)
    line(.79)
    label(.07,.769,'The line appears in both observing groups',13,True)
    m=np.load('field.npz')
    for i,(k,title) in enumerate([('early','25 + 30 October 2025'),('late','31 October 2025')]):
        ax=fig.add_axes([.07+.441*i,.565,.414,.158])
        im=gaussian_filter(m[k][0],1.15)
        ax.imshow(im,cmap='magma',vmin=-3.5,vmax=16,origin='lower',extent=[-2.9,11.5,-4.5,4.5],interpolation='bilinear')
        ax.add_patch(Circle((0,0),.93,color='#9AFFFF',fill=False,lw=1.2))
        ax.set_xticks([0,4,8]);ax.set_yticks([-3,0,3]);ax.tick_params(labelsize=8,pad=2)
        ax.set_title(title,fontsize=9,color=ink,pad=5)
    label(.07,.537,'The rings mark the target. Brighter peaks lie to the west. Axes show arcseconds west and north.\nBoth maps use the same brightness scale, with a local continuum removed from 7057–7062 Å.',8.7,False,muted)
    d=np.load('compact.npz')
    ax=fig.add_axes([.116,.31,.36,.14])
    for tag,idx,col in [('First pair',[0,1],teal),('Last pair',[2,3],brown)]:
        w,v=[np.mean([d[f'{j}-O3-{k}'] for j in idx],0) for k in ['w','spec']]
        ax.plot(w,v,drawstyle='steps-mid',color=col,lw=1.25,label=tag)
    ax.set_xlim(7048,7071);ax.set_xticks([7050,7060,7070]);ax.set_xlabel('Air wavelength (Å)')
    ax.spines[['top','right']].set_visible(False)
    ax.set_ylabel('Flux density¹');ax.tick_params(labelsize=8)
    ax.legend(loc='upper left',fontsize=7,frameon=False)
    label(.534,.465,'Companion line checks',11,True)
    for i,t in enumerate(read('supports.csv')[-4:]):
        y=.413-i*.027
        name={'weak':'[O III] 4959','Hb':'Hβ','Ha':'Hα','O2':'[O II]'}[t['line']]
        label(.534,y,name,9)
        score=float(t['score'])
        bar=fig.add_axes([.64,y-.013,.19,.016])
        bar.barh([0],[score],color=teal if score>=3 else '#93AABC')
        bar.axvline(3,c=ink,lw=1)
        bar.set(xlim=(0,3.6),ylim=(-.6,.6));bar.axis('off')
        label(.853,y,f'{score:.2f}',9,True)
    label(.534,.298,'Only Hβ reaches the threshold of three\ncontrol scatters. Three lines were required.',8.5,False,muted)
    line(.24)
    label(.07,.224,'A possible redshift near 0.410',12,True)
    label(.07,.191,'If the line is [O III] 5007, the luminosity distance is about 2.31 Gpc under Planck18. The line\nwidth on the sky is comparable to the local image blur. No separate optical host is established.\nThe same position lacks a close match in the catalog rows inspected. Novelty remains open.',9.6)
    label(.07,.105,'¹ Flux density in 10⁻²⁰ erg s⁻¹ cm⁻² Å⁻¹. Control scatter comes from 432 nearby positions. The spectra, maps\nand earlier trial reuse the same ESO program 116.28YT.001 observations. The later blocks share one night.',8.5,False,muted)
    fig.savefig('signal.pdf',dpi=115)
if __name__=='__main__':page()
