"""Build a self-contained review brief from the saved figures and decision tables."""
from pathlib import Path
from matplotlib.backends.backend_pdf import PdfPages
from matplotlib.lines import Line2D
import matplotlib.pyplot as plt
import matplotlib as mpl
import csv
root=Path(__file__).resolve().parent
mpl.rcParams.update({'pdf.fonttype':42,'font.family':'DejaVu Sans'})
navy='#142d43'
teal='#087269'
muted='#446073'
def put(x,y,t,size=10,color=navy,bold=False,url=None,align='left'):
    glyph=fig.text(x/612,1-y/792,t,ha=align,va='top',color=color,fontsize=size,linespacing=1.43,weight='bold' if bold else 'normal',url=url)
    return glyph
def rule(y):
    fig.add_artist(Line2D([42/612,570/612],[1-y/792]*2,transform=fig.transFigure,color='#c8d8dc',linewidth=.75))
def page(i,title,subtitle):
    global fig
    fig=plt.figure(figsize=(8.5,11),dpi=100)
    put(42,32,'OBSERVATIONAL ASTRONOMY     /     FIELD NOTES',8.5,teal,True)
    put(570,32,'17 DEC 2026',8.5,muted,True,align='right')
    rule(53)
    put(42,68,title,20,navy,True)
    put(42,101,subtitle,10.4,muted)
    rule(748)
    put(42,759,'OPEN RESEARCH     /     No confirmed new object',8.5,muted)
    put(570,759,f'{i}   /   4',8.5,muted,True,align='right')
def tile(y,path,width=528):
    p=plt.imread(root/path)
    h=width*p.shape[0]/p.shape[1]
    ax=fig.add_axes([(612-width)/1224,1-(y+h)/792,width/612,h/792])
    ax.imshow(p);ax.set_axis_off()
def end():
    pdf.savefig(fig,dpi=175)
    plt.close(fig)
def ref(y,t,path):
    put(42,y,t,9,teal,True,url='https://arxiv.org/abs/'+path)
def row(y,a,b,c,d,head=False):
    for x,t in zip([42,211,331,450],[a,b,c,d]):
        put(x,y,t,9.6,teal if head else navy,head)
def data(p):
    with (root/p).open() as f:return list(csv.DictReader(f))
d='more-muse/des0603/'
s='spt-ne/carbon/'
e='more-muse/erass/'
distance=data(d+'distance.csv')[0]
with PdfPages(root/'evidence-brief.pdf',metadata={'Title':'Where the strongest signals stand','Author':'Astronomy research workspace'}) as pdf:
    page(1,'A compact source beside the Carousel Lens','90.98990°  −35.97093°    /    Gas redshift 0.4956    /    Separate galaxy unconfirmed')
    tile(126,d+'evidence.png')
    put(42,471,'The gas and the arc lie at different redshifts',13,navy,True)
    put(42,496,'The turquoise circle marks a compact oxygen emitter. The diagonal arc is a more distant\ngalaxy at z ≈ 1.432. Cluster member 2667, in yellow, is 2.84″ from the emission peak.\nThat gap corresponds to about 18 kpc in projection if they are at the same distance.')
    rule(557)
    for x,name,value in [(42,'Luminosity distance',f"{float(distance['luminosity_Gpc']):.2f} Gpc"),(233,'Angular diameter distance','1.29 Gpc'),(428,'Lookback time','5.16 billion years')]:
        put(x,572,name,8.6,muted,True);put(x,591,value,14,teal,True)
    put(42,623,'Distances use the Planck 2018 cosmology and the gas redshift. The spectra do not establish\na stellar redshift for the faint optical peak. Gas from a neighboring galaxy remains possible.',9.5,muted)
    put(42,676,'Data and earlier identifications',10.3,navy,True)
    put(42,695,'ESO MUSE 114.27K4.001    /    HST 16773    /    Euclid DR1 Wide tile 102034444',9,muted)
    ref(715,'Carousel Lens survey, Tables 2 and 3   ↗   arXiv 2601.14422','2601.14422')
    end()
    page(2,'What repeated across observations','The oxygen lines support the redshift. The full three-line replication test failed.')
    row(140,'Observation date','[O III] 5007','[O III] 4959','Hβ 4861',True)
    rule(159)
    rep=[t for t in data(d+'replication.csv') if t['label']=='peak']
    for i,label in enumerate(['9 Sep 2022','30 Sep 2023']):row(171+i*22,label,*[f"{float(t['score']):.2f}" for t in rep[3*i:3*i+3]])
    put(42,224,'Fixed line sums divided by local scatter in 36 neighboring channels. The older observations\nmissed Hβ. The two later nights in December 2024 and January 2025 each show all three\nlines. The four dates span 28 months and use 24 distinct raw exposures.',9.7,muted)
    put(42,288,'Hubble and Euclid both detect light near the gas',13,navy,True)
    tile(314,d+'prediction.png')
    put(42,470,'The circles mark the optical position predicted from Hubble. The Euclid fit uses the same\nposition for a point source and an extended one, with a separate model for the arc.')
    put(42,524,'Why the shape remains open',13,navy,True)
    put(42,550,'A combined Hubble fit gives an apparent width of 0.30″ × 0.15″. A comparison star is\nabout 0.10″ wide. Only one of the two individual exposures favors the shape measured\nin the other. Euclid sees the light but cannot resolve its shape with the required confidence.')
    put(42,617,'With the same central mask at every position, 19 of 276 simulated point sources showed\nat least as much apparent extension. The preset test allowed fewer than 1%. The gas is\nalso unresolved in MUSE. The data do not distinguish a galaxy from an emitting cloud.')
    put(42,696,'The most useful new evidence would be a resolved stellar spectrum at the gas redshift,\nseparate from the arc and member 2667.',9.7,teal,True)
    end()
    page(3,'Two other signals and their limits','The original SPT field and a known quasar lens both yielded useful redshift evidence.')
    put(42,134,'SPT northeast   /   Carbon trial 95',13,navy,True)
    tile(158,s+'angles.png',482)
    put(42,330,'At 62.819737°, −48.315922°, carbon and oxygen emission supports z ≈ 2.6627. Light\nextends northwest from the peak. Earlier Euclid lens inspectors highlighted this region.\nTheir figure does not establish which component emits the lines. The arc cannot support\na new-object claim. The conditional luminosity distance is about 22.54 Gpc.',9.7)
    ref(399,'Euclid Q1 XXXIII, Figure 8a   ↗   arXiv 2503.15330','2503.15330')
    rule(430)
    put(42,447,'eRASS1 J050129.5−073309   /   Central galaxy',13,navy,True)
    tile(471,e+'registration.png',436)
    put(42,632,'The quasar images A and B anchor the registration. Calcium absorption places the brighter\ncentral galaxy near z ≈ 0.770, about 4.92 Gpc in luminosity distance. The gold galaxy marker\nuses the rounded published position. Both central light peaks have Hubble catalog entries.\nThe fainter peak has no secure redshift.',9.5)
    ref(710,'Discovery of the lensed quasar   ↗   arXiv 2304.02499','2304.02499')
    end()
    page(4,'Two tests of object identity','The SPT source has resolved light. The ESO 399-20 knot has a repeatable gas velocity.')
    put(42,132,'SPT northeast 84   /   A plausible earlier detection',13,navy,True)
    tile(157,'spt-ne/blend84/second.png',494)
    put(42,317,'At 62.804145°, −48.317131°, four MUSE blocks support z ≈ 0.41259. The corresponding\nluminosity distance is 2.32 Gpc under Planck18. The green circle marks a resolved Euclid\npeak with apparent widths of 0.37″ × 0.28″. The cross marks DR11 0626m482-10305,\n0.364″ away. None of 18 fits finds a second positive point source at the cross. Among\n39 faint, crowded matches nearby, 12 have offsets above 0.35″. The catalog entry could\ninclude this object.',9.6)
    rule(414)
    put(42,430,'ESO 399-20   /   A compact knot in a rotating galaxy',13,navy,True)
    tile(455,'more-muse/eso399/north.png',497)
    put(42,617,'The circles mark the predicted position near 301.74118°, −34.54807°. The first three nights\nand two reserved nights show Hα and [N II] at the same location. Both lines give z ≈ 0.02584,\nabout 200 km/s above the nucleus. Nearby gas has a similar velocity. If associated with the\nhost, the knot shares its estimated luminosity distance of 114 Mpc. The sharpest observation\nis consistent with a point source. Its intrinsic shape and source of ionization remain open.',9.6)
    put(42,711,'All 38 raw exposures were distinct. No positive wide-field trial passed validation.',9.7,teal,True)
    end()
