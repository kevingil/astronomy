from testlines import *
from scipy.signal import correlate
keys=['Hgamma','NeIII','OIIb','Hdelta','H9']
Y,X=np.mgrid[-90:91,-90:91]*.2
def obtain(job):
    j,k=job
    t=read('../reg.csv')[j]
    lam=dict(lines())[k]
    a,b=float(t['sx']),float(t['sy'])
    ra=x0-.2*a/(3600*np.cos(np.radians(y0)))
    dec=y0+.2*b/3600
    path=t['url'].split('&CIRCLE')[0]+f'&CIRCLE={ra}+{dec}+0.006&BAND={(lam-17)*1.e-10:.9e}+{(lam+17)*1.e-10:.9e}'
    for trial in range(3):
        try:
            r=requests.get(path,timeout=100);r.raise_for_status()
            with fits.open(io.BytesIO(r.content)) as h:
                assert ' '.join(h[0].header[q] for q in h[0].header if q.startswith('PROV'))==t['raw']
                f=h['DATA'].data.astype('f')
                w=WCS(h['DATA'].header)
                wave=w.spectral.pixel_to_world_values(np.arange(len(f)))*1.e10
                i,v=w.celestial.all_world2pix(x0,y0,0)
                x,y=i+a,v+b
                dx=wave-lam
                Q=abs(dx)<13.5
                A=np.stack([np.exp(-.5*(dx/1.25)**2)/(1.25*np.sqrt(2*np.pi)),dx*0+1,dx])[:,Q]
                img=(np.linalg.pinv(A.T)[0]@f[Q].reshape(Q.sum(),-1)).reshape(f.shape[1:])
                dat=map_coordinates(img,[y+Y/.2,x+X/.2],order=1,cval=np.nan)
                assert np.isfinite(dat[90,90])
                print(k,j,np.isfinite(dat).sum(),flush=True)
                return dict(j=j,k=k,url=path,sha=hashlib.sha256(r.content).hexdigest(),x=x,y=y),dat
        except Exception as e:
            print(k,j,repr(e)[:80],flush=True)
            if trial==2:raise
def sample(d):
    sel=(np.hypot(X,Y)>2)&(np.hypot(X,Y)<15)&(np.indices(X.shape)[0]%7==6)&(np.indices(X.shape)[1]%7==6)
    y,x=np.mgrid[-7:8,-7:8]*.2
    r=np.hypot(x,y)
    q=(r<1.42)
    A=np.stack([np.exp(-.5*(r/.36)**2)/(2*np.pi*1.8**2),x*0+1,x,y])
    b=np.zeros(x.shape);b[q]=np.linalg.pinv(A[:,q].T)[0]
    z=correlate(np.nan_to_num(d),b,mode='same')
    valid=distance_transform_edt(np.isfinite(d))>7.2
    z[~valid]=np.nan
    center=z[83:98,83:98].ravel()
    return np.r_[center,z[sel]]
def score(data):
    rows=[]
    y,x=np.mgrid[-7:8,-7:8]*.2
    for k in keys:
        for group,J in [('early',[0]),('late',[1,2,3,4]),('all',range(5))]+[(str(j),[j]) for j in range(1,5)]:
            f=np.mean([data[k+str(j)] for j in J],axis=0)
            sky=f[225:];sky=sky[np.isfinite(sky)]
            m=np.median(sky);s=mad(sky,scale='normal')
            im=f[:225].reshape(15,15)
            p=np.unravel_index(np.nanargmax(im),im.shape)
            rows.append(dict(line=k,group=group,flux=round(float(f[112]),2),sigma=round(float(s),2),contrast=round(float((f[112]-m)/s),2),above=int(sum(sky>=f[112])),n=len(sky),peak_w=round(x[p],2),peak_n=round(y[p],2)))
    return rows
if __name__=='__main__':
    jobs=[(j,k) for k in keys for j in range(5)]
    stamps={};log=[]
    with ThreadPoolExecutor(4) as pool:
        for t,d in pool.map(obtain,jobs):
            log.append(t);stamps[t['k']+str(t['j'])]=sample(d).astype('f')
            save('spatial.csv',log);np.savez_compressed('controls.npz',**stamps)
    save('control.csv',score(stamps))
