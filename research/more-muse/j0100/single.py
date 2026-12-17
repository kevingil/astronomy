from screen import *
from gather import gs,cubes
import time
ra,dec=w.all_pix2world(55,54,0)
def get(j):
    offset=read(dest/f'offset-{j}.csv')[0]
    dx,dy=[float(offset[n]) for n in ('dx','dy')]
    t=blocks[j]
    a,b=ra+dx*.2/3600/np.cos(np.deg2rad(dec)),dec-dy*.2/3600
    url=gs.make('https://dataportal.eso.org/dataPortal/soda/sync',ID=t['access_url'].split('ID=')[-1],
            CIRCLE=f'{a:.8f} {b:.8f} 0.0012',BAND='4.8e-7 9.3e-7')
    p=dest/f'native-{j}.npz'
    if p.with_suffix('.csv').exists():return read(p.with_suffix('.csv'))[0]
    for k in range(3):
        try:
            r=gs.requests.get(url,timeout=120)
            r.raise_for_status()
            with fits.open(gs.io.BytesIO(r.content)) as h:
                hdr=h[0].header
                raw=' '.join(hdr[f] for f in hdr if f.startswith('PROV'))
                assert raw==t['raw']
                d=h['DATA'].data
                w0=WCS(h['DATA'].header)
                assert w0.wcs.ctype[2]=='AWAV'
                v=w0.spectral.pixel_to_world_values(np.arange(len(d)))*1e10
                px,py=np.array(w0.celestial.all_world2pix(ra,dec,0))-[dx,dy]
                y,x=np.indices(d.shape[1:])
                x,y=(x-px)*.2,(y-py)*.2
                row=dict(j=j,block=t['obs_id'],raw=raw,url=url,sha=hashlib.sha256(d.tobytes()).hexdigest())
                np.savez(p,d=d,v=v,x=x,y=y)
                save(p.with_suffix('.csv'),[row])
                print(j,d.shape,flush=True)
                return row
        except Exception as err:
            if k==2:raise
            print(str(err)[:95],flush=True)
            time.sleep(4)
if __name__=='__main__':
    with gs.ThreadPoolExecutor(2) as pool:
        save('native.csv',list(pool.map(get,early+late)))
