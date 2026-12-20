from field2 import *
import field2
def get(job):
    j,k=job
    t=cubes.blocks[j]
    u,v=[float(shifts[j][r]) for r in ('dx','dy')]
    url=make('https://dataportal.eso.org/dataPortal/soda/sync',ID=t['access_url'].split('ID=')[-1],CIRCLE=f'{a+u*.2/3600/c} {b-v*.2/3600} 0.00145',BAND=f'{(k-52)*1e-10:.7e} {(k+52)*1e-10:.7e}')
    r=requests.get(url,timeout=100)
    r.raise_for_status()
    with fits.open(io.BytesIO(r.content)) as hd:
        h=hd[0].header
        assert ' '.join(h[key] for key in h if key.startswith('PROV'))==t['raw']
        d=hd['DATA'].data
        w=WCS(hd['DATA'].header)
        l=w.spectral.pixel_to_world_values(np.arange(len(d)))*1e10
        x,y=w.celestial.all_world2pix(a,b,0)
        np.savez_compressed(dest/f'line-{j}-{k}.npz',cube=d,x=x-u,y=y-v,l=l)
        return dict(j=j,k=k,url=url,block=t['obs_id'],sha=hashlib.sha256(d.tobytes()).hexdigest(),unit=hd['DATA'].header['BUNIT'],frame=hd['DATA'].header.get('SPECSYS'))
if __name__=='__main__':
    with ThreadPoolExecutor(2) as p:save('ancillary.csv',list(p.map(get,[(j,k) for j in range(4) for k in [6492,6135,6670,9065]])))
