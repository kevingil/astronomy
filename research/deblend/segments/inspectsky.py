from selectpeaks import *
import matplotlib.pyplot as plt
from matplotlib.patches import Circle
from astropy.visualization import simple_norm
def show():
    m,w,l,v=image('NE')
    rows=read('NE-positions.csv')
    cats=[q for q in read('../../ab/catalog/catalog.csv') if q['field']=='NE' and q['survey']=='LS']
    fig,axs=plt.subplots(2,3,figsize=(10.4,7.1),layout='constrained')
    details=[]
    for ax,(k,trial,title) in zip(axs.flatten(),[(42,16,'242 recovery'),(60,22,'NE 60 and 80'),(551,107,'North of the plume'),(169,169,'NE 169'),(103,149,'NE 103'),(538,375,'NE 538')]):
        t=rows[k]
        a,b=float(t['ra']),float(t['dec'])
        j,i=int(t['px']),int(t['py'])
        arr=m[i-34:i+35,j-34:j+35]
        scale=mad(arr.ravel(),scale='normal')
        ax.imshow(np.arcsinh((arr-np.median(arr))/scale),origin='lower',extent=(-3.45,3.45,-3.45,3.45),cmap='magma',vmin=-1.3,vmax=np.arcsinh(np.percentile(arr,99.98)/scale))
        for q in cats:
            x,y=w.all_world2pix(float(q['ra']),float(q['dec']),0)
            x,y=.1*(x-j),.1*(y-i)
            if max(abs(x),abs(y))<3.4:ax.plot(x,y,'+',c='lime',ms=10,mew=1.4)
        for q in rows:
            x,y=(int(q['px'])-j)/10,(int(q['py'])-i)/10
            if max(abs(x),abs(y))<3.05 and (float(q['strength'])>12 or q['id']==str(k)):
                ax.add_patch(Circle((x,y),.12,fc='none',ec='#60eaff',lw=.75))
                ax.text(x+.07,y+.15,q['id'],fontsize=7,color='white')
        for q in read('NE-maps.csv'):
            if int(q['trial'])==trial and q['line']=='main' and q['stage']!='all':
                ax.add_patch(Circle((float(q['dx']),float(q['dy'])),.24,fc='none',ec='orange' if q['stage']=='early' else 'white',lw=1))
                details.append(q)
        ax.set(title=title,xticks=[-2,0,2],yticks=[-2,0,2])
    save('display.csv',details)
    fig.savefig('sources.png',dpi=105)
if __name__=='__main__':show()
