"""Display the 5 predicted lines and independent chronological extractions."""
from direct import *
from repeat95 import groups
from controls import solve
from matplotlib.lines import Line2D
def plot():
    rows=read('component-spectra.csv')
    fig,axs=plt.subplots(2,3,figsize=(11.4,5.9),layout='constrained',sharex='col',sharey=True)
    for i,(kind,title) in enumerate([('gas','Line peak'),('bright','Bright neighbor')]):
        for j,((group,ls),label) in enumerate(zip(groups,['C III] 1907, 1909','O III] 1666','C IV 1548, 1551'])):
            ax=axs[i,j]
            l=air(np.array(ls)*3.6627)
            for u in l:ax.axvline(u,c='#777777',ls='--',lw=.8)
            ax.axhline(0,c='#bbbbbb',lw=.6)
            for ids,col,name in [(['0','1'],'#035d79','Earlier blocks'),(['2','3'],'#b44818','Later blocks')]:
                data=[np.array([[float(t['air']),float(t[kind])] for t in rows if t['block']==q]).T for q in ids]
                v,y=np.mean(data,axis=0)
                win=np.abs(v-l.mean())<=28
                v,y=v[win],y[win]
                bg=np.abs(v-l.mean())>9
                y=y-np.polyval(np.polyfit(v[bg]-l.mean(),y[bg],1),v-l.mean())
                ax.step(v,y,where='mid',c=col,lw=1.4,label=name)
            ax.set_xlim(l.mean()-16,l.mean()+16)
            ax.ticklabel_format(axis='x',useOffset=False)
            ax.spines[['top','right']].set_visible(False)
            if i==0:ax.set_title(label)
            if j==0:ax.set_ylabel(title+'\nFitted amplitude')
            if i==1:
                ticks=np.arange(round(l.mean()/10)*10-10,round(l.mean()/10)*10+11,10)
                ax.set_xticks(ticks)
    axs[0,0].legend(frameon=False,fontsize=8,loc='upper right')
    fig.supxlabel('Observed air wavelength (Å)')
    fig.savefig('components.png',dpi=115)
if __name__=='__main__':plot()
