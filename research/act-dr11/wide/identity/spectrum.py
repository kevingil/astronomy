from maps import *
def query(t):
    j=int(t['j'])
    a,b=float(t['sx']),float(t['sy'])
    ra=x0-.2*a/(3600*np.cos(np.radians(y0)))
    dec=y0+.2*b/3600
    u=t['url'].split('&CIRCLE')[0]+f'&CIRCLE={ra}+{dec}+0.0012'
    for trial in range(3):
        try:
            r=requests.get(u,timeout=120);r.raise_for_status()
            with fits.open(io.BytesIO(r.content)) as h:
                raw=' '.join(h[0].header[k] for k in h[0].header if k.startswith('PROV'))
                assert raw==t['raw']
                w=WCS(h['DATA'].header)
                assert w.wcs.ctype[2]=='AWAV'
                f=h['DATA'].data.astype('f')
                wave=w.spectral.pixel_to_world_values(np.arange(len(f)))*1.e10
                i,v=w.celestial.all_world2pix(x0,y0,0)
                x,y=i+a,v+b
                Y,X=np.indices(f.shape[1:])
                X,Y=(X-x)*.2,(Y-y)*.2
                R=np.hypot(X,Y)
                good=(R<1.42)&(np.isfinite(f).mean(axis=0)>.95)
                assert good.sum()>135 and np.min(R)<.15
                spatial=np.exp(-.5*(R/.36)**2)/(2*np.pi*1.8**2)
                A=np.stack([spatial,X*0+1,X,Y,X**2,X*Y,Y**2])[:,good]
                spectra=np.array([np.linalg.pinv(A[:n].T)[0]@f[:,good].T for n in (4,7)])
                print(j,f.shape,good.sum(),np.isfinite(spectra).mean(),wave[[0,-1]],flush=True)
                assert np.isfinite(spectra).mean()>.9
                return dict(j=j,url=u,sha=hashlib.sha256(r.content).hexdigest(),x=x,y=y,n=good.sum(),start=wave[0],step=wave[1]-wave[0],count=len(f)),spectra.astype('f')
        except Exception as e:
            print(j,repr(e)[:120],flush=True)
            if trial==2:raise
if __name__=='__main__':
    with ThreadPoolExecutor(3) as pool:
        jobs=list(pool.map(query,read('../reg.csv')))
    save('inputs.csv',[j[0] for j in jobs])
    np.savez_compressed('spectra.npz',**{str(i):j[1] for i,j in enumerate(jobs)})
