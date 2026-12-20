from resident import *
from scipy.signal import correlate
from scipy.ndimage import gaussian_filter,map_coordinates
from scipy.stats import median_abs_deviation as mad
def geom(j):
    t=cubes.blocks[j]
    url=make('https://dataportal.eso.org/dataPortal/soda/sync',ID=t['access_url'].split('ID=')[-1],CIRCLE=f'{gs.a} {gs.b} 0.0075',BAND='7.100e-7 7.145e-7')
    r=requests.get(url,timeout=90)
    r.raise_for_status()
    with fits.open(io.BytesIO(r.content)) as hd:
        w=WCS(hd['DATA'].header).celestial
        d=hd['DATA'].data
        m=np.nanmedian(d,axis=0)
        im,w1,_,_=align.camera('i')
        yy,xx=np.indices(m.shape)
        u,v=w1.all_world2pix(*w.all_pix2world(xx,yy,0),0)
        ref=map_coordinates(im,[v,u],order=1)
        def filt(a):
            a=np.nan_to_num(a,nan=np.nanmedian(a))
            a=gaussian_filter(a,1)-gaussian_filter(a,5)
            return np.clip(a/mad(a.ravel(),scale='normal'),-4,9)
        a,b=filt(ref),filt(m)
        z=correlate(a,b,mode='full',method='fft')/(np.linalg.norm(a)*np.linalg.norm(b))
        iy,ix=np.unravel_index(z.argmax(),z.shape)
        row=dict(j=j,dx=ix+1-a.shape[1],dy=iy+1-a.shape[0],height=z.max(),size=m.shape[0],url=url,sha=hashlib.sha256(d.tobytes()).hexdigest())
        print(row,flush=True)
        return row
if __name__=='__main__':
    with ThreadPoolExecutor(2) as p:save('geometry.csv',list(p.map(geom,range(4))))
