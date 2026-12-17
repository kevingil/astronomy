"""Select peaks in a common Euclid segment, including reflection residuals."""
from products import *
from scipy.ndimage import map_coordinates,distance_transform_edt
from collections import Counter
def image(key):
    a,b,dir,prefix,_=field(key)
    m,h=fits.getdata(dir/(prefix+'VIS.fits'),header=True)
    w=WCS(h).celestial
    f=np.load(key+'-map.npz')
    labels=f['labels']
    assert hashlib.sha256(labels.tobytes()).hexdigest()==next(t['labels'] for t in read('maps.csv') if t['field']==key)
    v=WCS(fits.Header.fromstring(f['header'].item()))
    return m,w,labels,v
def select(key):
    a,b,dir,prefix,off=field(key)
    m,w,l,v=image(key)
    cat=read(key+'-mer.csv')
    catalog={int(t['segmentation_map_id']):t for t in cat}
    points=w.all_world2pix(np.array([[float(t['ra']),float(t['dec'])] for t in cat]),0)
    tree=cKDTree(points)
    dr=fits.getdata(cache/'prior-tractorDR11')
    dr=dr[dr['brick_primary']]
    tractor=cKDTree(w.all_world2pix(np.array([dr['ra'],dr['dec']]).T,0))
    x0,y0=w.all_world2pix(a,b,0)
    # Both products share the DR1 pixel lattice.
    corners=np.array([[0,0],[m.shape[1]-1,m.shape[0]-1]])
    delta=v.all_world2pix(w.all_pix2world(corners,0),0)-corners
    print(key,m.shape,delta)
    assert np.max(abs(delta-np.rint(delta[0])))<.01
    dx,dy=np.rint(delta[0]).astype(int)
    lab=np.zeros_like(m,dtype=l.dtype)
    y,x=np.indices(m.shape)
    use=(x+dx>=0)&(x+dx<l.shape[1])&(y+dy>=0)&(y+dy<l.shape[0])
    lab[use]=l[y[use]+dy,x[use]+dx]
    broad=gaussian_filter(m,5)
    z=gaussian_filter(m,.8)-broad
    noise=mad(z.ravel(),nan_policy='omit',scale='normal')
    z=np.nan_to_num(z/noise)
    ok=(abs(x-x0)<365)&(abs(y-y0)<365)
    peak=(z==maximum_filter(z,5))&(z>=4.5)&ok
    prim={}
    for i,j in zip(*np.where(peak&(lab>0))):
        sid=int(lab[i,j])
        if sid not in prim or z[i,j]>z[prim[sid]]:prim[sid]=(i,j)
    mirror=np.zeros_like(z)
    for sid,(i,j) in prim.items():
        yy,xx=np.where(lab[max(0,i-46):i+47,max(0,j-46):j+47]==sid)
        yy+=max(0,i-46)
        xx+=max(0,j-46)
        sel=(2*i-yy>=0)&(2*i-yy<m.shape[0])&(2*j-xx>=0)&(2*j-xx<m.shape[1])
        yy,xx=yy[sel],xx[sel]
        mirror[yy,xx]=z[yy,xx]-z[2*i-yy,2*j-xx]
    residual=(mirror==maximum_filter(mirror,5))&(mirror>=7)&(z>=3)&ok
    keep=[]
    for sel,tag,stat in [(peak,'peak',z),(residual,'residual',mirror)]:
        for i,j in sorted(zip(*np.where(sel)),key=lambda p:-stat[p]):
            if any((i-q[0])**2+(j-q[1])**2<3.5**2 for q in keep):continue
            keep.append((i,j,tag))
    rows=[]
    for i,j,tag in keep:
        sid=int(lab[i,j])
        y1,x1=prim.get(sid,(i,j))
        dist=.1*np.hypot(x1-j,y1-i)
        u,d=w.all_pix2world(j,i,0)
        tree11=tractor.query([j,i])[0]*.1
        near=tree.query([j,i])[0]*.1
        rows.append(dict(id=len(rows),field=key,tag=tag,ra=u,dec=d,x=(a-u)*3600*np.cos(np.radians(b)),y=(d-b)*3600,px=j,py=i,
                         strength=z[i,j],residual=mirror[i,j],segment=sid,object_id=catalog.get(sid,{}).get('object_id',''),sep=near,d11=tree11,
                         shift=dist,anchor_x=x1,anchor_y=y1,usable=0,other=int(sid>0 and dist>=.4)))
    p=np.array([[r['x'],r['y']] for r in rows])
    margin=[]
    for j in range(4):
        f=np.load(dir/f'{j}-6600.npz')
        cube=f['flux']
        w=WCS(fits.Header.fromstring(f['h'].item()))
        xy=np.array(w.all_world2pix(a,b,0))-[float(off[j][c]) for c in ['dx','dy']]
        dist=distance_transform_edt(np.pad(np.isfinite(cube[100]),1))[1:-1,1:-1]*.2
        margin.append(map_coordinates(dist,(xy+p/.2).T[::-1],order=1))
    for t,clear in zip(rows,np.min(margin,axis=0)):
        t.update(clear=round(clear,5),usable=int(clear>=1.86))
    print(key,len(rows),sum(t['usable'] for t in rows),Counter(t['tag'] for t in rows if t['other']*t['usable']),flush=True)
    save(key+'-positions.csv',rows)
if __name__=='__main__':
    for k in fields:select(k)
