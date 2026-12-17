"""Make absorption-weighted maps with neighboring velocity components projected out."""
from continuum import *
from scipy.ndimage import map_coordinates
windows=[(5050,5300),(5350,5750),(6020,6285),(6320,6850),(7190,7570),(7720,8090)]
def weights():
    d=np.load(cache/'local89.npz')['d'][:,0,0]
    noise=np.sqrt(np.mean((d-d.mean(axis=0))**2,axis=0))
    noise=gaussian_filter1d(noise,1.5)
    noise=np.maximum(noise,.65*np.median(noise))
    data,h=fits.getdata(cache/'sdss-0.fits',header=True)
    l=10**(h['COEFF0']+h['COEFF1']*np.arange(data.shape[1]))/1.00028
    # Scale to unit observed flux density in each separate section.
    parts=[]
    for left,right in windows:
        m=(wave>=left)&(wave<=right)&(abs(wave-5577)>13)&(abs(wave-5540)>21)
        m&=(abs((wave-4800+112.5)%225-112.5)>4)&(noise<np.median(noise)*2)
        for lam in [4340.47,4363.21,4685.68]:
            m&=abs(wave-lam*1.431)>12
        w=wave[m]
        t=np.interp(w/(1+np.array([.4314,.4256,.4294])[:,None]),l,data[0])
        t/=np.median(t,axis=1)[:,None]
        x=(w-w.mean())/(right-left)
        B=np.array([*t,x**0,x,x*x,x**3,x**4])
        scale=1/noise[m]
        f=np.zeros(len(wave))
        f[m]=np.linalg.pinv((B*scale).T)[0]*scale
        parts.append(f)
    return np.array(parts),noise
def maps(j):
    ra,dec,dir,_,off=field('NE')
    pos=locations()
    A,noise=weights()
    w=1/np.sum((A*noise)**2,axis=1)
    w/=w.sum()
    x,y=np.meshgrid(np.arange(-35,36)/10,np.arange(-35,56)/10)
    result=np.zeros((len(A),*x.shape))
    for k in bands:
        sel=(wave>=k)&(wave<k+225)
        if not A[:,sel].any():continue
        f=np.load(dir/f'{j}-{k}.npz')
        d=f['flux']
        assert hashlib.sha256(d.tobytes()).hexdigest()==read(dir/f'{j}-{k}.csv')[0]['science']
        wc=WCS(fits.Header.fromstring(f['h'].item()))
        px,py=np.array(wc.all_world2pix(ra,dec,0))-[float(off[j][c]) for c in ['dx','dy']]
        meta=next(r for r in read('alignment.csv') if int(r['j'])==j and int(r['k'])==k)
        xx=px+(x+pos[0,0]+float(meta['dx']))*5
        yy=py+(y+pos[0,1]+float(meta['dy']))*5
        u,v=int(xx.min())-2,int(yy.min())-2
        sl=d[:,v:int(yy.max())+4,u:int(xx.max())+4].astype(float)
        z=np.interp(wave[sel],f['wave'],np.arange(len(d)))
        i=z.astype(int)
        zz=(z-i)[:,None,None]
        cube=(1-zz)*sl[i]+zz*sl[i+1]
        for a,im in zip(result,np.tensordot(A[:,sel],cube,axes=1)):
            a+=map_coordinates(im,[yy-v,xx-u],order=1)
    print('map',j,flush=True)
    return result
def summarize(images):
    A,noise=weights()
    w=1/np.sum((A*noise)**2,axis=1)
    w/=w.sum()
    d=np.load(cache/'local89.npz')['d']
    rows=[]
    for stage,m in [('first',slice(2)),('later',slice(2,4)),('both',slice(4))]:
        for i,idx in enumerate(peaks[:3]):
            for mode in range(3):
                f=d[m,mode,i].mean(axis=0)
                for (lo,hi),r,a in zip(windows,w,A):
                    c=f[(wave>=lo)&(wave<=hi)]
                    rows.append(dict(stage=stage,id=idx,mode=mode,lo=lo,hi=hi,weight=r,amp=f@a,continuum=np.median(c),leave_out=f@((w@A-r*a)/(1-r))))
    save('windows.csv',rows)
    np.savez_compressed(cache/'map89.npz',images=images,w=w)
if __name__=='__main__':
    with ThreadPoolExecutor(2) as pool:cube=np.array(list(pool.map(maps,range(4))))
    summarize(cube)
