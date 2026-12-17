from inventory import *
folder=cache.parent/'gs347'
folder.mkdir(exist_ok=True)
blocks=sorted(read('muse.csv'),key=lambda t:t['t_min'])
starts=range(4800,9300,750)
def piece(job):
    j,start=job
    f=folder/f'{j}-{start}.npz'
    if f.exists() and f.with_suffix('.csv').exists():
        return read(f.with_suffix('.csv'))[0]
    t=blocks[j]
    url=make('https://dataportal.eso.org/dataPortal/soda/sync',ID=t['access_url'].split('ID=')[-1],
             CIRCLE=f'{a} {b} 0.004',BAND=f'{(start-25)*1e-10:.7e} {(start+775)*1e-10:.7e}')
    for n in range(3):
        try:
            r=requests.get(url,timeout=120)
            r.raise_for_status()
            with fits.open(io.BytesIO(r.content)) as h:
                hdr=h[0].header
                raw=' '.join(hdr[k] for k in hdr if k.startswith('PROV'))
                assert raw==t['raw']
                d=h['DATA'].data
                w=WCS(h['DATA'].header)
                assert w.wcs.ctype[2]=='AWAV' and len(d)>=639
                wave=w.spectral.pixel_to_world_values(np.arange(len(d)))*1e10
                row=dict(j=j,block=t['obs_id'],date=hdr['DATE-OBS'],raw=raw,start=start,url=url,science=hashlib.sha256(d.tobytes()).hexdigest())
                np.savez(f,wave=wave,flux=d,h=w.celestial.to_header().tostring())
                save(f.with_suffix('.csv'),[row])
                print(j,start,d.shape,flush=True)
                return row
        except Exception as e:
            print(str(e)[:150],flush=True)
            if n==2:raise
            time.sleep(5)
if __name__=='__main__':
    with ThreadPoolExecutor(3) as p:
        for mode,group in [('discover',[0,1]),('validate',[2,3,4])]:
            save(mode+'.csv',list(p.map(piece,[(j,k) for k in [7050,6300,4800,5550,7800,8550] for j in group])))
