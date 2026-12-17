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
fig, (left,right) = plt.subplots(1,2,figsize=(10,4.8),gridspec_kw={'width_ratios':[1,1.1]})
fig.subplots_adjust(left=.04,right=.958,top=.83,bottom=.19,wspace=.36)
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
fig.text(.5,.041,'Four blocks per feature     •     Filled points use catalog positions     /     Open points show the worst shift test',ha='center',color='#24475b',fontsize=10)
fig.savefig(out/'comparison.webp',dpi=145,pil_kwargs={'quality':92})
