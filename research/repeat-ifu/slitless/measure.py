from frames import *
from scipy.ndimage import gaussian_filter,median_filter,map_coordinates
from scipy.stats import median_abs_deviation as mad
import matplotlib.pyplot as plt
warnings.filterwarnings('ignore','All-NaN')
z=6.52109
lines={'OIII':.500824,'weak':.4960295,'Hb':.486268}
v=np.arange(3550,3871)*.001
dy=np.arange(-36,21)
def strip(r):
    x,y=float(r['x']),float(r['y'])
    path=dest/(r['name']+'-'+r['start']+'-'+r['n'])
    raw=path.read_bytes()
    assert hashlib.sha256(raw).hexdigest()==r['sha']
    a=np.frombuffer(raw,dtype='>f4').reshape(-1,2048).astype('f')
    wave,yp=solution(x,y)
    yp-=int(r['lo'])
    xp=np.interp(v,wave,np.arange(2048))
    yc=np.interp(v,wave,yp)
    assert min(yc)>36 and max(yc)+20<len(a)-1
    a-=np.nanmedian(a,axis=0)
    def regrid(d):
        return map_coordinates(d,[yc+dy[:,None],np.broadcast_to(xp,(len(dy),len(v)))],order=1,cval=np.nan)
    direct=regrid(a)
    vec=np.nanmedian(direct[:,abs(v-3.767)<.065],axis=1)
    k=np.argmax(np.where(abs(dy+27)<6,vec,-np.inf))
    mask=abs(dy-dy[k])<=3
    peak=np.average(dy[mask],weights=np.maximum(0,vec[mask]-np.nanmedian(vec)))
    with (dest/(r['name']+'-0-86400')).open('rb') as f:
        p=fits.Header.fromfile(f)
        h=fits.Header.fromfile(f)
        u,t=WCS(h).all_world2pix(36.110621,-47.19149,0)
        qi,qt=solution(u,t)
        pred=np.interp(3.767,qi,qt)-int(r['lo'])-np.interp(3.767,wave,yp)
    delta=peak-pred
    a-=median_filter(np.nan_to_num(a),size=(1,41))
    d=regrid(a)
    yy,xx=np.indices(d.shape)
    out=map_coordinates(d,[yy+delta,xx],order=1,cval=np.nan)
    return d,out,dict(name=r['name'],date=p['DATE-OBS'],expected=pred,observed=peak,delta=delta)
def test(d,label):
    a=np.nanmedian(d,axis=0)
    g=gaussian_filter(np.nan_to_num(a),(1.25,1.5))
    rows=[]
    for name,w in lines.items():
        lam=w*(1+z)
        mask=(abs(dy[:,None])<=17)&(abs(v-lam)<.045)&(abs(v-lam)>.006)
        sc=mad(g[mask],scale='normal')
        norm=(g-np.median(g[mask]))/sc
        k=np.argmin(abs(v-lam))
        i,j=np.unravel_index(np.argmax(np.where((abs(dy[:,None])<=2)&(abs(v-v[k])<=.0031),norm,-np.inf)),norm.shape)
        rows.append(dict(group=label,name=name,expected=lam,nearest=v[k],score=norm[36,k],max_local=norm[i,j],dlam=v[j]-lam,dy=dy[i],scale=sc))
    return rows,g
if __name__=='__main__':
    frames=read('frames.csv')
    orig,reg,shifts=zip(*map(strip,frames))
    save('qso.csv',list(shifts))
    rows=[]
    fig,axes=plt.subplots(3,3,figsize=(10,6.8))
    for kind,data in enumerate([orig,reg]):
        for j,(label,d) in enumerate([('first',data[:3]),('last',data[3:]),('all',data)]+[(str(i+1),[t]) for i,t in enumerate(data)]):
            t,g=test(d,('reg-' if kind else 'orig-')+label)
            rows.extend(t)
            if not kind or j>=3:continue
            for ax,r in zip(axes[j],t):
                scale=r['scale']
                x=(v-r['expected'])*1000
                ax.pcolormesh(x,dy,g/scale,cmap='RdBu_r',vmin=-4,vmax=4,shading='auto')
                ax.set(xlim=(-22,22),ylim=(-10,10))
                ax.add_patch(plt.Circle((0,0),2.4,fill=False,color='#141414',lw=.9))
                if j==0:ax.set_title({'OIII':'[O III] 5008','weak':'[O III] 4960','Hb':'Hβ'}[r['name']])
            axes[j,0].set_ylabel(label.capitalize()+'   ·   pixels')
    fig.supxlabel('Offset from the NIRSpec prediction (nm)')
    fig.tight_layout()
    fig.savefig('test.png',dpi=115)
    save('scores.csv',rows)
