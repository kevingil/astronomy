"""Exploratory simultaneous extraction of the two HST core positions."""
from resident import *
def extract(j):
    t=reg[j]
    a,b=float(t['ra']),float(t['dec'])
    q=(float(t['ratio_real'])+1j*float(t['ratio_imag']))*(.16+.86j)*scale
    ra,dec=a-q.real/3600/cos,b+q.imag/3600
    block=cubes.blocks[j]
    url=make('https://dataportal.eso.org/dataPortal/soda/sync',ID=block['access_url'].split('ID=')[-1],CIRCLE=f'{ra} {dec} 0.00018',BAND='4.8e-7 9.3e-7')
    for n in range(3):
        try:
            r=requests.get(url,timeout=130)
            r.raise_for_status()
            with fits.open(io.BytesIO(r.content)) as hd:
                h=hd[0].header
                assert ' '.join(h[k] for k in h if k.startswith('PROV'))==block['raw']
                w=WCS(hd['DATA'].header)
                d=hd['DATA'].data
                wave=w.spectral.pixel_to_world_values(np.arange(len(d)))*1e10
                row=dict(j=j,block=block['obs_id'],url=url,sha=hashlib.sha256(d.tobytes()).hexdigest())
                break
        except Exception as e:
            print(str(e)[:130],flush=True)
            if n==2:raise
            time.sleep(5)
    y,x=np.indices(d.shape[1:])
    u,v=coords(t,w.celestial,.16,.86)
    x=(x-u)*scale
    y=(y-v)*scale
    mats=[]
    for sigma in [.085,.15]:
        terms=[]
        for west,north in [(.075,.61),(.25,1.12)]:
            i,k=coords(t,w.celestial,west,north)
            terms.append(np.exp(-.5*((x-(i-u)*scale)**2+(y-(k-v)*scale)**2)/sigma**2))
        terms.extend([np.ones_like(x),x,y,x*y,x*x,y*y])
        matrix=np.array(terms).reshape(len(terms),-1).T
        mats.append(np.linalg.pinv(matrix)[:2])
    spectra=np.nan_to_num(d.astype('f').reshape(len(d),-1))@np.vstack(mats).T
    spectra[np.isfinite(d).mean(axis=(1,2))<.97]=np.nan
    print(j,d.shape,np.nanmedian(spectra,axis=0),flush=True)
    return row,[dict(j=j,wave=round(l,4),south=z[0],north=z[1],wide_south=z[2],wide_north=z[3]) for l,z in zip(wave,spectra)]
if __name__=='__main__':
    with ThreadPoolExecutor(2) as p:r=list(p.map(extract,range(6)))
    save('aperture.csv',[t for t,_ in r])
    save('spectra.csv',[t for _,data in r for t in data])
