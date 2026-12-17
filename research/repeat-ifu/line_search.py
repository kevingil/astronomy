from inspect_cube import *
from scipy.ndimage import gaussian_filter,maximum_filter,uniform_filter1d

warnings.filterwarnings('ignore',message='All-NaN slice encountered')
rest=np.array([5008.24,4960.295,4862.68,6564.61])
def filtered(i,phase):
    p,h,a,w,v=load(i,phase)
    assert h['BUNIT']=='MJy/sr' and np.allclose(np.diff(v),np.median(np.diff(v)))
    xy=np.array(w.all_world2pix(p['TARG_RA'],p['TARG_DEC'],0))
    yy,xx=np.indices(a.shape[1:])
    r=np.hypot(xx-xy[0],yy-xy[1])
    assert np.allclose(np.abs(np.linalg.det(w.pixel_scale_matrix))*3600**2,.01,atol=.0001)
    good=np.isfinite(a)
    sample=(r>=4.5)&(r<=19.5)&(good.mean(0)>.55)
    if sample.sum()<50:raise ValueError('insufficient sky coverage')
    sky=np.nanmedian(a[:,sample],axis=1)
    a=np.where(good,a-np.nan_to_num(sky[:,None,None]),0.)
    sig=(1.4,.92,.92)
    a=gaussian_filter(a,sig)
    wt=gaussian_filter(good.astype('f'),sig)
    a/=np.maximum(wt,.01)
    ok=wt>.86
    valid=uniform_filter1d(ok.astype('f'),11,axis=0)
    sm=uniform_filter1d(a,11,axis=0)
    off=14
    diff=a-.5*(np.roll(sm,off,axis=0)+np.roll(sm,-off,axis=0))
    ok&=(np.roll(valid,off,axis=0)>.8)&(np.roll(valid,-off,axis=0)>.8)
    ok[:20]=False
    ok[-20:]=False
    diff[~ok]=np.nan
    diff-=np.nanmedian(diff[:,sample],axis=1)[:,None,None]
    scale=1.4826*np.nanmedian(abs(diff[:,sample]),axis=1)
    scale=np.maximum(scale,np.nanmedian(scale)*.35)
    for k in range(0,len(a),120):
        loc=1.4826*np.nanmedian(abs(diff[max(0,k-60):k+180]),axis=0)
        diff[k:k+120]/=np.maximum(scale[k:k+120,None,None],loc)
    diff[~np.isfinite(diff)]=np.nan
    return p,w,v,diff,sample,xy

def score(z,x,y,sign,v,d):
    idx=np.rint((rest*(1+z)-v[0])/(v[1]-v[0])).astype(int)
    out=[]
    for l,n in enumerate(idx):
        if n<1 or n>=len(v)-1:
            out.append(np.nan)
        else:
            u=0 if l==0 else 1
            out.append(np.nanmax(sign*d[n-u:n+u+1,y,x]))
    return np.array(out)

def discovery(i):
    p,w,v,d,sample,xy=filtered(i,'early')
    cx,cy=np.rint(xy).astype(int)
    peaks=[]
    for sign in [1,-1]:
        s=np.where(sample[None]&np.isfinite(d),d*sign,-np.inf)
        k,y,x=np.where((s>=4.5)&(s==maximum_filter(s,(7,5,5))))
        ra,dec=w.all_pix2world(x,y,0)
        for l,(n,j,m) in enumerate(zip(k,y,x)):
            z=v[n]/rest[0]-1
            val=score(z,m,j,sign,v,d)
            cen=score(z,cx,cy,sign,v,d) if 0<=cy<d.shape[1] and 0<=cx<d.shape[2] else np.full(4,np.nan)
            which=3 if np.nan_to_num(val[3],nan=-999)>np.nan_to_num(val[2],nan=-999) else 2
            keeps=int(val[1]>=2.5 and val[which]>=2.5)
            peaks.append(dict(idx=i,field=p['TARGPROP'],visit=p['VISIT_ID'],sign=sign,
                 x=m,y=j,ra=round(ra[l],9),dec=round(dec[l],9),radius=round(.1*np.hypot(m-xy[0],j-xy[1]),3),
                 z=round(z,8),strong=round(val[0],3),weak=round(val[1],3),hb=round(val[2],3),
                 ha=round(val[3],3),central=round(cen[0],3),balmer=which,keep=keeps))
    return peaks

def manifest():
    return ''.join(hashlib.sha256((root/n).read_bytes()).hexdigest()+'  '+n+'\n' for n in
       ['protocol.md','line_search.py','inspect_cube.py','selected.csv','early.csv','peaks.csv','trials.csv'])

def validate(i,trials):
    p,w,v,d,sample,xy=filtered(i,'late')
    out=[]
    for r in trials:
        if int(r['idx'])!=i:continue
        assert p['VISIT_ID']!=r['visit']
        x,y=np.rint(w.all_world2pix(float(r['ra']),float(r['dec']),0)).astype(int)
        val=np.full(4,np.nan)
        if 0<=x<d.shape[2] and 0<=y<d.shape[1]:
            val=score(float(r['z']),x,y,int(r['sign']),v,d)
        triplet=val[[0,1,int(r['balmer'])]]
        out.append(dict(**r,late_visit=p['VISIT_ID'],late_x=x,late_y=y,late=' '.join('%.2f'%v for v in val),
                        covered=int(np.isfinite(triplet).all()),repeat=int(np.all(triplet>=[4,2,2]))))
    return out

if __name__=='__main__':
    phase=sys.argv[1]
    available=[int(t['idx']) for t in read(phase+'.csv') if not t['error']]
    if phase=='early':
        peaks=[]
        for i in available:
            q=discovery(i)
            peaks.extend(q)
            print(i,len(q),sum(r['keep'] for r in q),flush=True)
        save('peaks.csv',peaks)
        save('trials.csv',[r for r in peaks if r['keep']])
        with (root/'freeze.sha256').open('x') as h:h.write(manifest())
    else:
        assert (root/'freeze.sha256').read_text()==manifest()
        trials=read('trials.csv')
        rows=[]
        for i in available:
            if any(int(t['idx'])==i for t in trials):
                rows.extend(validate(i,trials))
        save('results.csv',rows)
