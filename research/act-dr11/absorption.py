"""Check fixed interstellar absorption predictions at ACT 192 with no velocity optimization."""
from red import *
lines={'FeII2344':2344.214,'FeII2374':2374.461,'FeII2383':2382.765,
       'FeII2587':2586.650,'FeII2600':2600.173,'MgII2796':2796.352,
       'MgII2803':2803.531,'MgI2853':2852.964,'CaK':3934.777,'CaH':3969.591}

def vacuum_to_air(w):
    s2=(1e4/w)**2
    return w/(1+.0000834254+.02406147/(130-s2)+.00015998/(38.9-s2))

def getblue(t):
    j=int(t['j'])
    dst=cache/f'act192-blue-{j}.fits'
    url=t['url'].replace('7.89e-7+9.349e-7','4.88e-7+6.22e-7')
    if not dst.exists():
        r=requests.get(url,timeout=90)
        r.raise_for_status()
        assert r.content.startswith(b'SIMPLE')
        dst.write_bytes(r.content)
    with fits.open(dst) as hd:
        h=hd[0].header
        assert ' '.join(h[k] for k in h if k.startswith('PROV'))==t['raw']
        a=hd['DATA'].data
        return dict(t,url=url,sha=hashlib.sha256(a.tobytes()).hexdigest())

def spectrum(t,dx=0,dy=0):
    j=int(t['j'])
    out=[]
    for label in ['blue-','']:
        with fits.open(cache/f'act192-{label}{j}.fits') as hd:
            a=hd['DATA'].data
            w=WCS(hd['DATA'].header)
            assert w.wcs.ctype[2]=='AWAV'
            v=w.spectral.pixel_to_world_values(np.arange(len(a)))*1e10
            y,x=np.indices(a.shape[1:])
            rad=np.hypot(x-float(t['x'])-dx,y-float(t['y'])-dy)
            flux=a[:,rad<3.1].sum(axis=1)-np.nanmedian(a[:,(rad>6)&(rad<10)],axis=1)*np.sum(rad<3.1)
            out.append((v,flux))
    return np.concatenate(out,axis=1)

if __name__=='__main__':
    obs=read('red-inputs.csv')
    with ThreadPoolExecutor(2) as pool:
        save('blue-inputs.csv',list(pool.map(getblue,obs)))
    data=[spectrum(t) for t in obs]
    rows=[]
    for key,l in lines.items():
        w=vacuum_to_air(l*2.146428)
        for phase,group in [('early',data[:1]),('late',data[1:]),('all',data)]:
            v=np.arange(w-70,w+70,1.25)
            f=gaussian_filter1d(np.mean([np.interp(v,u,a) for u,a in group],axis=0),1.45)
            ref=(abs(v-w)>10)&(abs(v-w)<60)
            s=(np.median(f[ref])-np.interp(w,v,f))/mad(f[ref],scale='normal')
            rows.append(dict(line=key,air=round(w,3),phase=phase,absorption_score=round(s,3)))
    save('absorption.csv',rows)
