"""Render measured [O III] 5007 and the position tests for the same field."""
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np
from scipy.interpolate import RegularGridInterpolator
from verify import HERE, grid, positions, measure

out = HERE.parents[1]/'assets'/HERE.name
out.mkdir(exist_ok=True,parents=True)
data = np.loadtxt(HERE/'measurements.csv',delimiter=',',skiprows=1)
result = np.array(list(measure(data)))
p,q = positions()
axis = (np.arange(512)-255.5)*2.4/512
y,x = np.meshgrid(axis,axis,indexing='ij')
images = []
for row in data[data[:,1]==3]:
    j = int(row[0])
    xy = grid(j)
    sample = RegularGridInterpolator((xy[::17,1],xy[:17,0]),row[2:291].reshape(17,17))
    images.append(sample((y+p[1],x+p[0])))
im = np.mean(images,axis=0)
stretch = np.arcsinh(np.maximum(im,0)/np.percentile(im,90)*3)
plt.imsave(out/'cutout.webp',stretch,origin='lower',cmap='inferno',pil_kwargs={'quality':91})
from stellar import audit
stellar = audit()
fig = plt.figure(figsize=(10,6.6))
left = fig.add_axes([.035,.35,.40,.577])
right = fig.add_axes([.57,.42,.39,.47])

left.imshow(stretch,cmap='inferno',extent=(-1.2,1.2,-1.2,1.2),origin='lower')
left.axis('off')
for (a,b),label,loc in [(p-p,'3648   fainter',(-.92,.83)),(q-p,'3647   brighter',(.36,-.87))]:
    left.scatter(a,b,s=160,edgecolor='#47f2f2',facecolor='none',lw=1.6)
    left.annotate(label,(a,b),xytext=loc,color='white',weight='bold',ha='center' if a else 'left',
                  arrowprops=dict(arrowstyle='-',color='white',shrinkB=10))
left.plot([-.99,-.49],[-.91,-.91],color='white',lw=2)
left.text(-.99,-.81,'0.5″',color='white')
left.set_title('[O III] 5007   /   N up, E left',pad=14,weight='bold',color='#19374b')
right.set_xlim(0,1.04)
right.set_ylim(-.55,4.55)
right.set_yticks(range(5),['Hα','[O III] 5007','[O III] 4959','Hβ','[O II]'])
right.axvline(1,color='#bb6938',ls='--')
for j,i,nominal,worst,*_ in result:
    level=4-i+(j-1.5)*.16
    right.plot([nominal,worst],[level]*2,color='#7fa3ac')
    right.scatter(nominal,level,color='#116c69',s=24)
    right.scatter(worst,level,facecolor='white',edgecolor='#116c69',s=24)
right.set_title('Squared residuals   /   3648 ÷ 3647',pad=14,weight='bold',color='#19374b')
right.spines[['right','top','left']].set_visible(False)
right.tick_params(length=0,pad=5)
right.set_xlabel('Lower favors 3648                         Tie',labelpad=7)
fig.text(.5,.287,'Four blocks per line    •    Filled points use catalog positions    /    Open points allow 0.12″ shifts',
         ha='center',color='#24475b',fontsize=10)
zax = fig.add_axes([.305,.080,.65,.134])
zax.set_xlim(.30,.447)
zax.set_ylim(-.5,2.5)
zax.set_yticks([0,1,2],['3647   /   starlight','3648   /   starlight','Gas near 3648'])
for side in ['top','left','right']:
    zax.spines[side].set_visible(False)
zax.tick_params(axis='y',length=0,pad=10)
zax.set_xticks([.30,.32,.34,.36,.38,.40,.42,.44])
zax.axvline(.32046,color='#116c69',alpha=.35)
zax.axvline(.424,color='#bb6938',alpha=.4)
zax.scatter(result[:,4],np.full(20,2),color='#116c69',s=42)
for row in stellar:
    if row['width'] and row['stage']!='both':
        zax.scatter(row['z'],int(row['id']==242)+(.13 if row['template']==23 else -.13),
                    color='#bb6938',marker='x' if row['template']==23 else 'o',s=30)
fig.text(.04,.241,'Redshift',color='#19374b',weight='bold',fontsize=12)
fig.text(.306,.241,'Joint fits in each half    /    ×  SDSS 023       ●  SDSS 024',color='#24475b',fontsize=10)
fig.savefig(out/'comparison.webp',dpi=150,pil_kwargs={'quality':91})
