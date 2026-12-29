"""Exploratory robust remeasurement at the paired positions using detector data."""
from scan import *
import matplotlib.pyplot as plt
from scipy.ndimage import gaussian_filter
from scipy.stats import median_abs_deviation as mad
import warnings
warnings.filterwarnings('ignore','All-NaN')
def data(r):
    def arr(prefix):
        path=cache/(r['name']+'-'+r[prefix+'start']+'-'+r['n'])
        raw=path.read_bytes()
        assert hashlib.sha256(raw).hexdigest()==r[prefix+'sha']
        return np.frombuffer(raw,dtype='>i4' if prefix else '>f4').reshape(-1,2048)
    d=arr('').astype('f')
    dq=arr('dq_').astype('int64')+int(r['zero'])
    return d,dq
lines={'5008':1,'4960':4960.295/5008.24,'Hb':4862.68/5008.24}
def center(t,q,f):
    x,y=detector(t,float(q['x']),float(q['y']))
    return project(x,y,float(q['wave'])*f,t['grism'][-1])
def measure(d,x,y,axis):
    if axis=='C':x,y,d=y,x,d.T
    yy,xx=np.mgrid[-4:5,-26:27]
    a,b=int(round(float(x))),int(round(float(y)))
    cut=d[b+yy,a+xx]
    u,v=xx+a-x,yy+b-y
    off=(abs(u)>=10)&(abs(u)<=24)
    cont=np.nanmedian(np.where(off,cut,np.nan),axis=1)
    wt=np.exp(-.5*((u/1.5)**2+(v/1.25)**2))
    wt[abs(u)>5]=0
    wt[~np.isfinite(cut)]=0
    flux=np.nansum((cut-cont[:,None])*wt)/np.sum(wt**2)
    return flux
def draw(t,q,f,d,lo):
    x,y=center(t,q,f)
    y-=lo
    yy,xx=np.mgrid[-11:11.1:.5,-11:11.1:.5]
    if t['grism']=='GRISMC':xx,yy=yy,xx
    a=map_coordinates(d,[y+yy,x+xx],order=1,cval=np.nan)
    return a-np.nanmedian(a)
if __name__=='__main__':
    trials=[table('trials.csv')[i] for i in [0,3]]
    res=[];raw=[];flags=[]
    controls=np.r_[-15:-5,6:16]
    fig,axes=plt.subplots(3,3,figsize=(9.2,9.2))
    for row,(group,axis) in enumerate([('6036','R'),('6036','C'),('6480','R')]):
        subset=[t for t in records if group in t['name'] and t['grism'][-1]==axis]
        vals={}
        maps={}
        for t in subset:
            r=next(m for m in table('strips.csv') if m['name']==t['name'])
            d,dq=data(r)
            lo=int(r['lo'])
            x0,y0=center(t,trials[1],lines['4960'])
            y0-=lo
            if group=='6480':
                yy,xx=np.indices(d.shape)
                m=(abs(yy-y0)<3.5)&(abs(xx-x0+16)<12)
                i,j=np.unravel_index(np.nanargmax(np.where(m,d,np.nan)),d.shape)
                flags.append(dict(name=t['name'],west_pix=float(x0),peak_x=j,peak_y=i+lo,maximum=d[i,j],dq=dq[i,j],dx=j-x0,dy=i-y0))
            d[(dq&1!=0)|(~np.isfinite(d))|(d==0)]=np.nan
            for name,f in lines.items():
                maps.setdefault(name,[]).append(draw(t,trials[1],f,d,lo))
                for q in trials:
                    x,y=center(t,q,f)
                    y-=lo
                    # Local comparison apertures displaced across the trace.
                    v=np.array([measure(d,x+(k if axis=='C' else 0),y+(k if axis=='R' else 0),axis) for k in np.r_[0,controls]])
                    vals.setdefault((name,q['id']),[]).append(v)
                    raw.append(dict(name=t['name'],line=name,id=q['id'],value=v[0],background=np.nanmedian(v[1:]),mad=mad(v[1:],scale='normal',nan_policy='omit')))
        for (name,idx),lst in vals.items():
            for stage,s in [('first',lst[:4]),('last',lst[4:]),('all',lst)]:
                v=np.nanmedian(s,axis=0)
                sig=mad(v[1:],scale='normal',nan_policy='omit')
                res.append(dict(program=group,axis=axis,stage=stage,line=name,id=idx,height=v[0],scatter=sig,contrast=(v[0]-np.nanmedian(v[1:]))/sig,positive=sum(q[0]>0 for q in s)))
        for ax,(name,imgs) in zip(axes[row],maps.items()):
            m=np.nanmedian(imgs,axis=0)
            ax.imshow(np.arcsinh(m/mad(m.ravel(),scale='normal',nan_policy='omit')),cmap='RdBu_r',vmin=-3,vmax=3,origin='lower',extent=(-11,11,-11,11))
            for q,color in zip(trials,['#03becf','#ffaf00']):
                dx,dy=np.array(center(t,q,lines[name]))-center(t,trials[1],lines[name])
                if axis=='C':dx,dy=dy,dx
                ax.add_patch(plt.Circle((dx,dy),2.25,fill=False,color=color,lw=1.6))
            if row==0:ax.set_title('[O III] '+name if name!='Hb' else 'Hβ')
        axes[row,0].set_ylabel(group+'  '+axis)
    fig.supxlabel('Along dispersion (pixels)')
    fig.supylabel('Across dispersion (pixels)')
    fig.tight_layout()
    fig.savefig('native.png',dpi=105)
    store('native.csv',raw)
    store('quality.csv',flags)
    store('robust.csv',res)
