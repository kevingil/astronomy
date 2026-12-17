"""Plot the spatial and spectroscopic evidence for the southern extension."""
from matplotlib.backends.backend_pdf import PdfPages
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
import matplotlib as mpl
import csv
from pathlib import Path
from astropy.cosmology import Planck18
mpl.rcParams.update({'pdf.fonttype':42,'font.family':'DejaVu Sans'})
navy='#142d43'
teal='#086e69'
muted='#455c71'
def put(x,y,t,size=10,color=navy,bold=False,url=None):
    fig.text(x/612,1-y/792,t,ha='left',va='top',color=color,fontsize=size,linespacing=1.4,weight='bold' if bold else 'normal',url=url)
def rule(y):
    fig.add_artist(Line2D([40/612,572/612],[1-y/792]*2,transform=fig.transFigure,color='#c8d8dc',linewidth=.8))
def page(i,title,sub):
    global fig
    fig=plt.figure(figsize=(8.5,11))
    put(40,30,'SPT J0411–4819     /     NORTHEAST FIELD',9,teal,True)
    put(492,30,'17 DEC 2026',9,muted,True)
    rule(50)
    put(40,65,title,19,navy,True)
    put(40,98,sub,10,muted)
    rule(746)
    put(40,758,'PUBLIC ARCHIVE ANALYSIS     /     Object identity and priority open',8.4,muted)
    put(541,758,f'{i}  /  2',8.4,muted,True)
def tile(y,path,width):
    p=plt.imread(path)
    h=width*p.shape[0]/p.shape[1]
    ax=fig.add_axes([(612-width)/1224,1-(y+h)/792,width/612,h/792])
    ax.imshow(p)
    ax.set_axis_off()
def finish():
    pdf.savefig(fig,dpi=170)
    plt.close(fig)
def read(n):
    with open(n+'.csv') as f:return list(csv.DictReader(f))
with PdfPages('plume.pdf',metadata={'Title':'Extended ionized gas in the SPT J0411 northeast field'}) as pdf:
    page(1,'A resolved plume of ionized gas','The emission lies south of WISEA J041115.33−481837.8, near redshift 0.431.')
    tile(126,'plume.png',535)
    put(40,517,'The velocity changes along the plume',13,navy,True)
    put(40,541,'The cyan cross marks the galaxy. The dashed lines enclose a 1.7″ strip oriented 15° east of\nsouth. The circled source is a separate catalog match excluded from the interpretation.\nThe first two MUSE blocks and the last two show the same elongated [O II] emission. Its\nvelocity falls by about 180–210 km/s between the 3″ and 11″ bin centers. Hβ shows a similar\ntrend. The dotted lines mark the [O II] wavelengths at the reference redshift.',9.8)
    put(40,632,'How far the evidence reaches',13,navy,True)
    dl=Planck18.luminosity_distance(.431).value/1000
    scale=Planck18.kpc_proper_per_arcmin(.431).value/60
    put(40,656,f'Planck18 gives a luminosity distance of {dl:.2f} Gpc and a scale of {scale:.2f} kpc per arcsecond.\nThe 11″ bin is {scale*11:.0f} projected kpc from the center. The 13″ bin overlaps a cataloged galaxy.\nIts emission could bias the velocity at that end. The data leave a gas bridge, a stripped tail\nand overlapping sources as competing explanations.',9.8)
    finish()
    page(2,'Separating gas from nearby galaxies','All four northeast MUSE blocks contain distinct input exposures. The last two share a night.')
    put(40,134,'Line velocities in km/s relative to z = 0.431',12.5,navy,True)
    columns=[(40,'Offset'),(135,'[O II] early'),(245,'[O II] later'),(360,'Hβ early'),(465,'Hβ later')]
    for x,t in columns:put(x,161,t,9.5,teal,True)
    rows=read('profiles')
    for i,n in enumerate([3,5,7,9,11,13]):
        at=184+20*i
        put(40,at,str(n)+'″',10)
        for (x,_),(line,group) in zip(columns[1:],[('O2','first'),('O2','later'),('Hb','first'),('Hb','later')]):
            v=float(next(r['velocity'] for r in rows if r['bin']==str(n) and r['group']==group and r['line']==line))
            put(x,at,('%.0f'%v).replace('-','−'),10)
    rule(308)
    put(40,324,'What survives masking',12.5,navy,True)
    put(40,348,'At offsets of 3″ and 5″ the observed full width at half maximum is 1.59–2.05″. The compact\nreference measures 0.83–0.97″. After excluding 1.1″ around bright peaks, [O II] and Hβ\nremain strongest along the plume among 24 directions, in both groups, across the 3–7″\nand 7–11″ intervals. These tracks overlap and were chosen after inspecting the maps. The\nrank is a check against a circular halo. It is not a false-alarm probability.',9.8)
    put(40,436,'Which sources are distinct?',12.5,navy,True)
    put(40,460,'At the far end, DR11 source 0626m482-10835 has stellar templates favoring z ≈ 0.4296\nand oxygen emission near z ≈ 0.4294. Peak 89, between the two galaxies, has compact\nvisible and infrared light at 62.814962°, −48.313324°. Its absorption fits disagree across\nepochs and its gas could be projected onto it. It has no secure stellar distance.',9.8)
    put(40,535,'Archive record and limits',12.5,navy,True)
    put(40,560,'MUSE program 116.28YT.001, blocks 4468235 and 4468238 on 25 and 30 October 2025,\nthen 4468241 and 4468244 on 31 October. Imaging comes from Euclid DR1 VIS. The data\nhave been searched before. The ionization mechanism and discovery priority remain open.\nSeveral fresh database requests failed. Their absence from the evidence is inconclusive.',9.8)
    put(40,644,'ESO Science Archive   /   MUSE observations',9.5,teal,True,'https://archive.eso.org/scienceportal/home?pos=62.8146,-48.31251&r=0.01')
    put(40,666,'Euclid public archive   /   IRSA',9.5,teal,True,'https://irsa.ipac.caltech.edu/Missions/euclid.html')
    put(40,705,'Velocities are descriptive fits. The two groups show repeatability and omit shared systematics.',8.8,muted)
    finish()
