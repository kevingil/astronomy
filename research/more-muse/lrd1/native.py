"""Test possible line spillover at a corner of the discovery grid."""
from gather import *
from scipy.optimize import least_squares
lines={'Ha':6562.80,'OII':3727.42,'Hb':4861.33,'weak':4958.91,'OIII':5006.84}
def job(arg):
    i,j,name=arg
    q=read('trials.csv')[i]
    t=cubes.blocks[j]
    ra,dec=map(float,(q['ra'],q['dec']))
    off=read(dest/f'offset-{j}.csv')[0]
    dx,dy=[float(off[k]) for k in ('dx','dy')]
    a=ra+dx*.2/3600/np.cos(np.deg2rad(dec))
    b=dec-dy*.2/3600
    lam=lines[name]*(1+float(q['z']))
    url=make('https://dataportal.eso.org/dataPortal/soda/sync',ID=t['access_url'].split('ID=')[-1],CIRCLE=f'{a:.8f} {b:.8f} 0.001',BAND=f'{(lam-32)*1.e-10:.7e} {(lam+32)*1.e-10:.7e}')
    path=dest/f'corner-{i}-{j}-{name}.npz'
    for attempt in range(3):
        try:
            if not path.exists():
                r=requests.get(url,timeout=100)
                r.raise_for_status()
                with fits.open(io.BytesIO(r.content)) as h:
                    hd=h[0].header
                    assert ' '.join(hd[k] for k in hd if k.startswith('PROV'))==t['raw']
                    d=h['DATA'].data
                    w=WCS(h['DATA'].header)
                    assert w.wcs.ctype[2]=='AWAV'
                    v=w.spectral.pixel_to_world_values(np.arange(len(d)))*1.e10
                    x0,y0=np.array(w.celestial.all_world2pix(ra,dec,0))-[dx,dy]
                    y,x=np.indices(d.shape[1:])
                    np.savez(path,d=d,v=v,x=(x-x0)*.2,y=(y-y0)*.2)
            data=np.load(path)
            d,v,x,y=[data[n] for n in ('d','v','x','y')]
            return dict(trial=i,j=j,block=t['obs_id'],line=name,lam=lam,sha=hashlib.sha256(d.tobytes()).hexdigest(),url=url)
        except Exception:
            if attempt==2:raise
            import time
            time.sleep(4)
if __name__=='__main__':
    with ThreadPoolExecutor(3) as pool:
        save('native.csv',list(pool.map(job,[(i,j,n) for i in (2,0,1) for n in ['OIII','Ha' if i==1 else 'OII'] for j in early+late])))
