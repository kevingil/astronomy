"""Native narrow-field MUSE cutouts around the AGN and the northern source."""
from core import *
def fetch_native(j):
    t=cubes.blocks[j]
    off=offsets[j]
    ra,dec=sky(cx+.28-float(off['dx'])*.02542,cy+.81-float(off['dy'])*.02542)
    url=make('https://dataportal.eso.org/dataPortal/soda/sync',ID=t['access_url'].split('ID=')[-1],CIRCLE=f'{ra} {dec} 0.00039',BAND='6.66e-7 6.83e-7')
    for n in range(3):
        try:
            r=requests.get(url,timeout=90)
            r.raise_for_status()
            with fits.open(io.BytesIO(r.content)) as hd:
                h=hd[0].header
                raw=' '.join(h[k] for k in h if k.startswith('PROV'))
                assert raw==t['raw']
                g=hd['DATA']
                w=WCS(g.header)
                v=w.spectral.pixel_to_world_values(np.arange(len(g.data)))*1e10
                q,u=np.indices(g.data.shape[1:])
                x,y=rel(*w.celestial.all_pix2world(u+float(off['dx']),q+float(off['dy']),0))
                np.savez_compressed(dest/f'native-{j}.npz',x=x-cx,y=y-cy,v=v,d=g.data)
                row=dict(j=j,raw=raw,unit=g.header['BUNIT'],url=url,science=hashlib.sha256(g.data.tobytes()).hexdigest())
                print(j,g.data.shape,row['unit'],flush=True)
                return row
        except Exception as e:
            print(j,n,str(e)[:140],flush=True)
            if n==2:raise
            time.sleep(5)
if __name__=='__main__':
    with ThreadPoolExecutor(2) as pool:save('native.csv',list(pool.map(fetch_native,narrow)))
