from field2 import *
from scipy.optimize import minimize
def one(j):
    t=cubes.blocks[j]
    u,v=[float(shifts[j][r]) for r in ('dx','dy')]
    url=make('https://dataportal.eso.org/dataPortal/soda/sync',ID=t['access_url'].split('ID=')[-1],CIRCLE=f'{gs.a+u*.2/3600/c} {gs.b-v*.2/3600} 0.0052',BAND='7.360e-7 7.460e-7')
    r=requests.get(url,timeout=110)
    r.raise_for_status()
    with fits.open(io.BytesIO(r.content)) as hd:
        h=hd[0].header
        assert ' '.join(h[key] for key in h if key.startswith('PROV'))==t['raw']
        d=hd['DATA'].data
        w=WCS(hd['DATA'].header).celestial
        x,y=w.all_world2pix(a,b,0)
        np.savez_compressed(dest/f'ties-{j}.npz',m=np.nanmedian(d,axis=0),x=x-u,y=y-v)
        return dict(j=j,url=url,block=t['obs_id'],sha=hashlib.sha256(d.tobytes()).hexdigest())
if __name__=='__main__' and 'fetch' in sys.argv:
    with ThreadPoolExecutor(2) as p:save('tie-data.csv',list(p.map(one,range(4))))
def register(j,band):
    from scipy.ndimage import shift
    f=np.load(dest/f'ties-{j}.npz')
    m=f['m']
    yy,xx=np.indices(m.shape)
    x,y=(xx-f['x'])*.2,(yy-f['y'])*.2
    p=np.load(next(dest.glob('*'+band+'*dr?.fits.npz')))
    h=WCS(fits.Header.fromstring(p['h'].item())).celestial
    scale=3600*np.sqrt(abs(np.linalg.det(h.pixel_scale_matrix)))
    u,v=h.all_world2pix(a-x/3600/c,b+y/3600,0)
    def norm(d):
        r=d-gaussian_filter(d,4)
        return np.clip(r/mad(r.ravel(),scale='normal'),-3,12)
    s=norm(gaussian_filter(np.nan_to_num(m,nan=np.nanmedian(m)),.55))
    d=map_coordinates(gaussian_filter(p['m'],.30/scale),[v-p['y'],u-p['x']],order=1)
    ref=norm(d)
    out=[]
    for label,mask in [('wide',np.ones(s.shape,bool)),('local',x*x+y*y<100),('east',x<0),('west',x>=0)]:
        use=mask&(np.hypot(x,y)>1.5)&(xx>13)&(yy>13)&(xx<m.shape[1]-14)&(yy<m.shape[0]-14)
        def score(p):
            dx,dy=p
            val=map_coordinates(ref,[yy[use]+dy,xx[use]+dx],order=3)
            return -np.corrcoef(val,s[use])[0,1]
        t=minimize(score,[0.,0.],bounds=[(-2,2)]*2)
        out.append(dict(j=j,band=band,area=label,dx=.2*t.x[0],dy=.2*t.x[1],corr=-t.fun))
    return out
if __name__=='__main__' and 'fit' in sys.argv:
    save('ties.csv',[r for j in range(4) for band in ['f200lp','f140w'] for r in register(j,band)])
