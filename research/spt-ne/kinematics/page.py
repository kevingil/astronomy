from panels import *
from matplotlib.colors import AsinhNorm
from strip226 import axis,t
plt.rcParams.update({'font.size':9,'axes.edgecolor':'#b9c5cf','xtick.color':'#30475e','ytick.color':'#30475e','pdf.fonttype':42})
fig=plt.figure(figsize=(8.3,10.8))
navy='#15334b';teal='#007a74';ochre='#a54a1e'
def text(x,y,s,n=10,color=navy,b=False):
    fig.text(x,y,s,va='top',color=color,fontsize=n,linespacing=1.38,weight='bold' if b else 'normal')
text(.075,.953,'SPT J0411    /    NORTHEAST      •      MUSE TRIAL 226',10,teal,True)
text(.075,.922,'A compact gas peak behind a spiral arm',20,navy,True)
text(.075,.878,'ICRS  62.814358°, −48.317349°     •     Gas redshift ≈ 0.4097     •     Luminosity distance ≈ 2.30 Gpc',10)
text(.075,.832,'01     Foreground light overlaps the emission',13,teal,True)
deep,meta,fields=data()
for i,(title,z) in enumerate(zip(['Euclid VIS detail','Foreground Hα','Shifted [O III] 5007'],[deep-gaussian_filter(deep,3),fields[3],fields[0]])):
    ax=fig.add_axes([.084+.294*i,.59,.241,.19])
    if i==0:
        y,x=np.mgrid[-40:41,-40:41]
        x=.1*(x-float(meta['dx']));y=.1*(y-float(meta['dy']))
    else:y,x=np.mgrid[-15:16,-20:16]*.2
    ax.pcolormesh(x,y,z,norm=AsinhNorm(linear_width=[.002,45,8][i],vmin=[-.006,-10,-3][i],vmax=[.025,750,65][i]),cmap='inferno',shading='nearest')
    ax.add_patch(Circle((u,v),.29,fill=False,ec='#4afff8',lw=1.35))
    ax.plot(*[[-.395],[.25]],'+',color='white',ms=7)
    if i==2:
        ax.plot([0,axis[0]*2.61],[0,axis[1]*2.61],ls=':',color='#4afff8',lw=1)
        ax.text(1.55,2.1,'224',color='#4afff8',fontsize=8,weight='bold')
    ax.set(xlim=(-3.4,2.4),ylim=(-2.8,3),aspect='equal',xlabel='West offset (″)',xticks=[-3,-2,-1,0,1,2])
    ax.set_title(title,color=navy,pad=5)
    if not i:ax.set_ylabel('North offset (″)')
text(.075,.544,'The circle marks 226. The white cross marks a residual in both sets of Euclid visits. It lies on a ridge\nthat follows the foreground arm at z ≈ 0.262. No separate optical peak is visible at the gas position.\nThe VIS panel subtracts a smoothed image. Each map uses its own brightness scale.',9.6)
text(.075,.47,'02     The gas velocity changes toward the bright source',13,teal,True)
ax=fig.add_axes([.142,.261,.472,.163])
for k,name,cc in [('O3','[O III] 5007',teal),('Ha','Hα',ochre)]:
    a=np.array([[float(r['velocity']) for r in read('flex.csv') if r['line']==k and r['train']==tag] for tag in ['early','late']])
    ax.fill_between(t,a.min(0),a.max(0),color=cc,alpha=.18)
    ax.plot(t,a.mean(0),'.-',color=cc,lw=1.4,label=name)
ax.legend(frameon=False,loc='upper right',fontsize=8)
ax.set(xlabel='From 226 toward 224 (arcsec)',ylabel='Velocity relative to 224 (km/s)',xlim=(-.05,2.65))
ax.grid(axis='y',alpha=.25)
text(.65,.419,'Gas measurements',10,teal,True)
text(.65,.391,'Line width on the sky\n0.75″ [O III]  •  0.77″ Hα\n\nProjected separation\n≈ 15 kpc at this redshift\n\nLookback time\n≈ 4.50 billion years',9.6)
text(.075,.202,'Lines show the mean of single-Gaussian velocity fits to the two observing groups. Shading spans\ntheir values. Neighboring positions share light. The bright source has its own velocity gradient.\nThe data cannot distinguish two galaxies from complex gas motions within one system.',9.6)
text(.075,.124,'Gas redshift supported. Intrinsic shape and independent object status remain open.',10.5,ochre,True)
text(.075,.094,'ESO 116.28YT.001, four MUSE blocks on three dates in October 2025. Euclid DR1 VIS mosaic and 11 visits.\nDistances use Planck18. The existing GALEX source 0.99″ away is an unresolved association risk.\nMeasurements, tests and limitations are in the accompanying kinematics report.',8.5)
fig.savefig('trial226.pdf')
