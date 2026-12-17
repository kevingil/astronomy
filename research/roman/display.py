from measure import *
import matplotlib.pyplot as plt
from scipy.ndimage import gaussian_filter
stacks=main()
fig,axes=plt.subplots(2,3,figsize=(9.6,7.2),facecolor='#101a27')
fig.subplots_adjust(left=.085,right=.98,top=.84,bottom=.12,wspace=.05,hspace=.07)
fig.text(.085,.935,'Roman  /  COSMOS',color='white',size=19,weight='bold')
fig.text(.085,.893,'24 October and 12 November 2026     •     Wide Field Instrument     •     Program 1049',size=11,color='#bcd2e5')
for col,k in enumerate(['E0489–5100','E0525–5274 (B)','COSMOS-Web 676074 outskirts']):
    for row,band in enumerate(['F062','F158']):
        ax=axes[row,col]
        if not row:ax.set_title(k,fontsize=11,color='white',pad=7)
        if not col:ax.set_ylabel(band,fontsize=13,color='white',labelpad=10)
        z=stacks[k,band]
        v=gaussian_filter(np.nan_to_num(z-np.nanmedian(z)),1.2)
        sig=np.median(abs(v-np.median(v)))*1.4826
        ax.imshow(v,vmin=-2*sig,vmax=6*sig,cmap='gray',origin='lower',extent=[-2.025,2.025,-2.025,2.025])
        ax.add_patch(plt.Circle((0,0),.20,color='#ffb430',fill=False,lw=1.4))
        ax.set_xticks([]);ax.set_yticks([])
        ax.plot([-1.8,-.8],[-1.74,-1.74],lw=2,color='white')
        for sp in ax.spines.values():sp.set_visible(False)
        if col==2:
            y,x=np.unravel_index(np.argmax(v),v.shape)
            print(band,'brightest pixel east/north',round((40-x)*.05,2),round((y-40)*.05,2))
fig.text(.085,.066,'Orange rings mark the emission positions (0.20″ radius). White bars span 1″. North is up and east is left.',color='white',size=10)
fig.text(.085,.028,'Median stacks, smoothed for display. Contrast is scaled separately in each panel.',color='#bcd2e5',size=10)
fig.savefig('cosmos.jpg',dpi=155,pil_kwargs={'quality':89})
