"""Test the repeated apparent carbon pairs against the two known quasar images."""
from resident import *
def extract(job):
    j,key=job
    t=reg[j]
    a,b=float(t['ra']),float(t['dec'])
    q=(float(t['ratio_real'])+1j*float(t['ratio_imag']))*complex(*relative(*targets[key]))*scale
    ra,dec=a-q.real/3600/cos,b+q.imag/3600
    block=cubes.blocks[j]
    url=make('https://dataportal.eso.org/dataPortal/soda/sync',ID=block['access_url'].split('ID=')[-1],CIRCLE=f'{ra} {dec} 0.000048',BAND='4.8e-7 9.3e-7')
    r=requests.get(url,timeout=100)
    r.raise_for_status()
    with fits.open(io.BytesIO(r.content)) as hd:
        h=hd[0].header
        assert ' '.join(h[k] for k in h if k.startswith('PROV'))==block['raw']
        w=WCS(hd['DATA'].header)
        d=hd['DATA'].data
        wave=w.spectral.pixel_to_world_values(np.arange(len(d)))*1e10
        row=dict(j=j,image=key,block=block['obs_id'],url=url,sha=hashlib.sha256(d.tobytes()).hexdigest())
        z=np.nanmean(d,axis=(1,2))
        return row,np.interp(np.arange(4800.,9300,1.25),wave,z)
if __name__=='__main__':
    with ThreadPoolExecutor(2) as p:r=list(p.map(extract,[(j,k) for j in [1,3,5] for k in 'AB']))
    save('quasar.csv',[t for t,_ in r])
    keys=[str(t['j'])+t['image'] for t,_ in r]
    save('quasar-flux.csv',[dict(air=4800+1.25*i,**dict(zip(keys,z))) for i,z in enumerate(np.array([a for _,a in r]).T)])
