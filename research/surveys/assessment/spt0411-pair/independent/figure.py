"""Render the independent observations and the exposure-level check."""
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np
from infrared import read,LINES
import csv
fig=plt.figure(figsize=(10.2,6.6),facecolor='#fbfaf7')
navy='#142941'
ink='#375367'
teal='#007777'
orange='#a94b21'
fig.text(.066,.914,'Does Euclid see the same gas?',fontsize=23,weight='bold',color=navy)
fig.text(.067,.856,'SPT J0411   /   Infrared spectra of the blended pair at the predicted hydrogen line',fontsize=12,color=ink)
rest=LINES['Pa_delta']*1.32046
for j,(tag,col,title) in enumerate([('wide',orange,'Wide survey'),('deep',teal,'Deep survey')]):
 ax=fig.add_axes([.094+j*.469,.42,.382,.31])
 w,f,m,q,v,n=read(tag)
 sel=(np.abs(w-rest)<200)&(v>0)&((m.astype(int)&1)==0)
 x=w[sel]-rest
 a=np.column_stack((np.exp(-.5*(x/20)**2),np.ones(len(x)),x/200))
 b=np.linalg.lstsq(a/np.sqrt(v[sel])[:,None],f[sel]/np.sqrt(v[sel]),rcond=None)[0]
 y=f[sel]-(a[:,1:]@b[1:])
 ax.set_facecolor('#fbfaf7')
 ax.axvspan(-24,24,color=col,alpha=.09)
 ax.axvline(0,color=col,lw=1,ls=':')
 ax.axhline(0,color=ink,lw=.7)
 ax.errorbar(x,y*100,yerr=np.sqrt(v[sel])*100,fmt='o',ms=3.5,lw=.7,color=ink,alpha=.75)
 xx=np.arange(-200,201)
 ax.plot(xx,100*b[0]*np.exp(-.5*(xx/20)**2),color=col,lw=2.6)
 ax.set_title(title+'    /    '+('peak' if j==0 else 'dip'),loc='left',fontsize=14,weight='bold',color=col,pad=12)
 ax.spines[['top','right']].set_visible(False)
 ax.spines[['bottom','left']].set_color('#b2bec2')
 ax.set_xlim(-190,190);ax.set_ylim(-6.5,9)
 ax.set_xticks([-150,-75,0,75,150])
 ax.tick_params(colors=ink,labelsize=9)
 ax.set_xlabel('Offset from 13,273.5 Å',color=ink,fontsize=10)
 if j==0:ax.set_ylabel('Residual flux density¹',color=ink,fontsize=10)
fig.text(.067,.263,'The apparent peak does not repeat.',fontsize=15,weight='bold',color=navy)
fig.text(.067,.207,'Only one of three wide-survey exposures shows a strong excess. The deeper spectrum',fontsize=11,color=ink)
fig.text(.067,.166,'shows no matching peak. Neither extraction separates the two spots of light.',fontsize=11,color=ink)
fig.text(.067,.094,'¹ Units of 10⁻¹⁸ erg s⁻¹ cm⁻² Å⁻¹ after removing a local continuum. Bars show pipeline errors only.',fontsize=9,color=ink)
fig.text(.067,.055,'ESA / Euclid DR1 NISP     •     Fixed-width fit at Paschen δ for z = 0.32046     •     The host remains uncertain.',fontsize=9,color=ink)
fig.savefig('repeat.png',dpi=170)
