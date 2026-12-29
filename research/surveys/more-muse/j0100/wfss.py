from frames import *
from scipy.ndimage import map_coordinates,gaussian_filter,median_filter
from scipy.stats import median_abs_deviation as mad
import matplotlib.pyplot as plt
warnings.filterwarnings('ignore','All-NaN')
lines=[.4960295,.500824,.656461]
z0=7421.54/1215.67-1
v=np.arange(2940,4131)*.001
dy=np.arange(-14,15)
def strip(r):
    path=dest/(r['name']+'-'+r['start']+'-'+r['n'])
    raw=path.read_bytes()
    assert hashlib.sha256(raw).hexdigest()==r['sha']
    d=np.frombuffer(raw,dtype='>f4').reshape(-1,2048).astype('f')
    w,y=solution(float(r['x']),float(r['y']))
    y-=int(r['lo'])
    assert min(y)>14 and max(y)<len(d)-15
    xp=np.interp(v,w,np.arange(2048),left=-30,right=2080)
    yp=np.interp(v,w,y)
    d-=np.nanmedian(d,axis=0)
    d-=median_filter(np.nan_to_num(d),size=(1,41))
    return map_coordinates(d,[yp+dy[:,None],np.broadcast_to(xp,(len(dy),len(v)))],order=1,cval=np.nan)
def normalize(d):
    im=np.nanmedian(d,axis=0)
    a=gaussian_filter(np.nan_to_num(im),(1.25,1.5))
    sig=median_filter(np.nanmedian(abs(a),axis=0),71)*1.4826
    return im,a/np.maximum(sig,1.e-12)
if __name__=='__main__':
    records=read('frames.csv')
    d=np.array([strip(t) for t in records])
    fig,axes=plt.subplots(3,2,figsize=(11,6.8))
    rows=[]
    for ax,label in zip(axes,['02101','04101','combined']):
        use=[label in t['name'] or label=='combined' for t in records]
        im,a=normalize(d[use])
        for axis,(l,h) in zip(ax,[(2.987,3.1),(3.95,4.05)]):
            cut=(v>l)&(v<h)
            axis.imshow(a[:,cut],extent=(l,h,-14,14),aspect='auto',origin='lower',vmin=-4,vmax=4,cmap='RdBu_r')
            for rest in lines:
                wave=rest*(1+z0)
                if l<wave<h:
                    axis.plot([wave*(1-500/299792),wave*(1+150/299792)],[3,3],lw=1.5,color='#212121')
            axis.set_ylabel(label+'   ·   pixels')
        for dv in range(-500,151,25):
            waves=np.array(lines)*(1+z0)*(1+dv/299792)
            for y in range(-2,3):
                m=np.interp(waves,v,a[y+14])
                rows.append(dict(label=label,dv=dv,offset=y,weak=m[0],strong=m[1],Ha=m[2]))
        print(label,np.max([sorted([r[k] for k in ('weak','strong','Ha')])[-2] for r in rows if r['label']==label]),flush=True)
    fig.supxlabel('Predicted observed wavelength (µm)')
    fig.tight_layout()
    fig.savefig('grism.png',dpi=110)
    save('grism-test.csv',rows)
