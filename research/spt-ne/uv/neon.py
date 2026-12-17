"""Integrated line maps at the optical redshift of the UV-pattern interloper."""
from display import *
from fit import centroid
def maps(t):
    y,x=np.mgrid[-4:4.01:.05,-4:4.01:.05]
    out=[]
    for j in range(4):
        for b,lines in [(4800,[('NeV3346',4786.6),('NeV3426',4901.5)]),(6825,[('Hb',6958.1)]),(7050,[('OIII5007',7164.8)])]:
            v,a,xy=load(j,b)
            cx,cy=xy+[2*(int(t['j'])-70),2*(int(t['i'])-70)]
            for name,l in lines:
                g=np.abs(v-l)
                on=g<6.5
                bg=(g>9)&(g<22)
                m=a[on].sum(axis=0)-a[bg].mean(axis=0)*on.sum()
                f=map_coordinates(m,[cy+y/.2,cx+x/.2],order=1)
                u,w,s,h,level=centroid(f,x,y)
                out.append(dict(block=j,line=name,west=u,north=w,sigma=s,height=h,image=f))
    return out
if __name__=='__main__':
    t=next(q for q in read('results.csv') if q['sign']==q['repeat']=='1')
    rows=maps(t)
    fig,axes=plt.subplots(2,4,figsize=(10,5.15),layout='constrained')
    for j,axrow in enumerate(axes):
        for ax,line in zip(axrow,['NeV3346','NeV3426','Hb','OIII5007']):
            q=[r for r in rows if r['line']==line and r['block']//2==j]
            img=np.mean([r.pop('image') for r in q],axis=0)
            bg=np.hypot(*np.mgrid[-4:4.01:.05,-4:4.01:.05])>3
            rms=mad(img[bg],scale='normal')
            a=np.arcsinh((img-np.median(img[bg]))/rms)
            ax.imshow(a,origin='lower',extent=(-4,4,-4,4),cmap='magma',vmin=-1,vmax=max(3,a.max()))
            ax.add_patch(plt.Circle((0,0),.62,color='cyan',fill=False,lw=.7))
            ax.set_title(line+'   '+['early','late'][j])
            ax.axis('off')
    save('neon.csv',rows)
    fig.savefig('neon.png',dpi=125)
