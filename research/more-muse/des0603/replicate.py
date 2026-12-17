from linefit import *
from scipy.signal import correlate
from scipy.optimize import minimize
import align
items=[t for t in read('extra.csv') if t['obs_id'] in ('3226115','3506424')]
def freeze():
    return ''.join(hashlib.sha256(Path(n).read_bytes()).hexdigest()+'  '+n+'\n' for n in ['replication.md','replicate.py','linefit.py','field2.py','extra.csv','muse.csv','trials.csv','tests.csv','distance.csv','align.py','imaging.csv'])
def fetch(i,k):
    t=items[i]
    x0,y0=(gs.a,gs.b) if not k else (a,b)
    u,v=(0,0) if not k else [float(read('independent-wcs.csv')[i][s]) for s in ['dx','dy']]
    rad=.0067 if not k else .00235
    lo,hi=(7000,7130) if not k else (k-48,k+48)
    url=make('https://dataportal.eso.org/dataPortal/soda/sync',ID=t['access_url'].split('ID=')[-1],CIRCLE=f'{x0+u*.2/3600/c} {y0-v*.2/3600} {rad}',BAND=f'{lo*1e-10:.7e} {hi*1e-10:.7e}')
    r=requests.get(url,timeout=120)
    r.raise_for_status()
    with fits.open(io.BytesIO(r.content)) as hd:
        h=hd[0].header
        raw=' '.join(h[key] for key in h if key.startswith('PROV'))
        assert raw
        d=hd['DATA'].data
        w=WCS(hd['DATA'].header)
        assert w.wcs.ctype[2]=='AWAV'
        l=w.spectral.pixel_to_world_values(np.arange(len(d)))*1e10
        x,y=w.celestial.all_world2pix(a,b,0)
        row=dict(i=i,k=k,block=t['obs_id'],url=url,sha=hashlib.sha256(d.tobytes()).hexdigest(),raw=raw)
        if not k:
            m=np.nanmedian(d,axis=0)
            im,ref,_,_=align.camera('i')
            yy,xx=np.indices(m.shape)
            p,q=ref.all_world2pix(*w.celestial.all_pix2world(xx,yy,0),0)
            def norm(a):
                a=np.nan_to_num(a,nan=np.nanmedian(a))
                f=gaussian_filter(a,1)-gaussian_filter(a,5)
                return np.clip(f/mad(f.ravel(),scale='normal'),-4,9)
            g,s=norm(map_coordinates(im,[q,p],order=1)),norm(m)
            iy,ix=np.unravel_index(correlate(g,s,mode='same').argmax(),s.shape)
            ix-=s.shape[1]//2;iy-=s.shape[0]//2
            inner=np.s_[32:-32,32:-32]
            def score(off):
                dx,dy=off
                tmp=map_coordinates(g,[yy[inner]+dy,xx[inner]+dx],order=1)
                return -np.corrcoef(s[inner].ravel(),tmp.ravel())[0,1]
            p=minimize(score,[ix,iy],bounds=[(n-3,n+3) for n in [ix,iy]])
            print(i,p.x,-p.fun,flush=True)
            row.update(dx=p.x[0],dy=p.x[1],corr=-p.fun)
        else:
            assert raw==read('independent-wcs.csv')[i]['raw']
            np.savez_compressed(dest/f'rep-{i}-{k}.npz',cube=d,x=x-u,y=y-v,l=l)
        return row
def measure(i,k,line):
    f=np.load(dest/f'rep-{i}-{k}.npz')
    d=f['cube']
    assert hashlib.sha256(d.tobytes()).hexdigest()==next(t['sha'] for t in read('rep-data.csv') if int(t['i'])==i and int(t['k'])==k)
    yy,xx=np.indices(d.shape[1:])
    x,y,l=(xx-f['x'])*.2,(yy-f['y'])*.2,f['l']
    center=line*1.49562
    mask=abs(l-center)
    ref=(mask>13)&(mask<36)
    prof=np.exp(-.5*((l-center)/1.65)**2)
    rows=[]
    img=(prof@(d-np.nanmedian(d[ref],axis=0)).reshape(len(l),-1)).reshape(x.shape)
    for label,u,v in [('peak',0,0),('2667',x2,y2)]+[(str(j),4*np.cos(j*np.pi/6),4*np.sin(j*np.pi/6)) for j in range(12)]:
        r=np.hypot(x-u,y-v)
        sci=d-np.nanmedian(d[:,(r>1.6)&(r<2.5)],axis=1)[:,None,None]
        spec=np.nansum(sci[:,r<.8],axis=1)
        g=spec-np.polyval(np.polyfit(l[ref],spec[ref],1),l)
        def flux(t):return np.dot(g,np.roll(prof,t))*1.25*np.sqrt(2)
        control=mad([flux(t) for t in range(-27,28) if abs(t)>9],scale='normal')
        z=least_squares(lambda p:p[0]*np.exp(-.5*((l-p[1])/p[2])**2)-g,[max(g[mask<5]),center,1.3],bounds=([-np.inf,center-3,.65],[np.inf,center+3,4]),loss='soft_l1',f_scale=mad(g[ref],scale='normal'))
        def spatial(p):
            dx,dy,sig,h,bg=p
            return (h*np.exp(-.5*((x-u-dx)**2+(y-v-dy)**2)/sig**2)+bg-img)[r<1.35]
        p=least_squares(spatial,[0,0,.4,max(0,max(img[r<.5])),0],bounds=([-.6,-.6,.1,0,-np.inf],[.6,.6,.95,np.inf,np.inf]),loss='soft_l1',f_scale=mad(img.ravel(),scale='normal'))
        rows.append(dict(i=i,k=k,label=label,flux=flux(0),scatter=control,score=flux(0)/control,wave=z.x[1],dw=z.x[1]-center,dx=p.x[0],dy=p.x[1],offset=np.hypot(*p.x[:2]),bound=int(np.any(p.active_mask) or np.any(z.active_mask))))
    return rows
if __name__=='__main__':
    file=Path('replication.sha256')
    if not file.exists():file.write_text(freeze())
    assert file.read_text()==freeze()
    if 'fetch' in sys.argv:
        with ThreadPoolExecutor(2) as p:
            geo=list(p.map(lambda i:fetch(i,0),range(2)))
            save('independent-wcs.csv',geo)
            raw=[s for t in read('muse.csv')+geo for s in t['raw'].split()]
            assert len(raw)==len(set(raw)) and min(t['corr'] for t in geo)>.45
            save('rep-data.csv',list(p.map(lambda t:fetch(*t),[(i,k) for i in range(2) for k,_ in keys[:3]])))
    save('replication.csv',[t for i in range(2) for k,line in keys[:3] for t in measure(i,k,line)])
