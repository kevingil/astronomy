"""Plot fixed-aperture spectra in the two independent sets."""
from fit import *
import matplotlib.pyplot as plt

fig,axes=plt.subplots(2,4,figsize=(11.5,5.3),sharex=True)
for row,k,z,labels in [(0,84,.41259,['Hb','weak','OIII','Ha']),(1,116,.4252,['OII','Hb','weak','OIII'])]:
    spectra=[]
    titles=dict(Hb='Hβ',weak='[O III] 4959',OIII='[O III] 5007',Ha='Hα',OII='[O II] blend')
    for j in range(4):
        v,a,x,y=arrays(k,j)
        spectra.append((v,extract(v,a,x,y,.17 if k==84 else 0,-.17 if k==84 else 0)))
    for ax,label in zip(axes[row],labels):
        mu=rest[label]*(1+z)
        for j,color,phase in [(0,'#075899','Discovery'),(2,'#cc5b20','Last night')]:
            vv=(spectra[j][0]+spectra[j+1][0])/2
            f=(spectra[j][1]+spectra[j+1][1])/2
            ix=abs(vv-mu)<11
            ax.plot(vv[ix]-mu,f[ix],lw=1.35,color=color,label=phase)
        ax.set_title(titles[label]+f'   {mu:.1f} Å',fontsize=10)
        ax.axvline(0,lw=.8,color='#555',ls='--')
        ax.axhline(0,lw=.5,color='#aaa')
        ax.spines[['right','top']].set_visible(False)
        ax.tick_params(labelsize=8)
        ax.set_xticks([-8,-4,0,4,8])
    axes[row,0].set_ylabel(f'#{k}   z ≈ {z}',fontweight='bold')
fig.text(.5,.015,'Offset from predicted wavelength in air (Å)',ha='center')
fig.legend(*axes[0,0].get_legend_handles_labels(),loc='upper center',ncols=2,frameon=False)
fig.tight_layout(rect=[0,.05,1,.92])
fig.savefig(base/'profiles.png',dpi=135)
