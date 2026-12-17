from loaddeep import *

def registration(f,w):
    vis=read('../../../deblend/NE-positions.csv')
    x,y=w.all_world2pix([float(i['ra']) for i in vis],[float(i['dec']) for i in vis],0)
    a=np.column_stack((x,y))
    inside=(np.max(abs(a-110),axis=1)<100)&(np.linalg.norm(a-110,axis=1)>17)
    im=gaussian_filter(np.nan_to_num(f),1.2)
    sky=np.median(im)
    noise=mad(im,axis=None,scale='normal')
    j,i=np.where((maximum_filter(im,9)==im)&(im>sky+6*noise))
    d,ind=cKDTree(np.c_[i,j]).query(a)
    used=set()
    matches=[]
    for n in np.flatnonzero(inside&(d<7)):
        ix,iy=i[ind[n]],j[ind[n]]
        if ind[n] in used or min(ix,iy,219-ix,219-iy)<6:continue
        used.add(ind[n])
        yy,xx=np.mgrid[-5:6,-5:6]
        patch=im[iy+yy,ix+xx]
        def model(t):
            dx,dy,s,A,b,g,h=t
            return (A*np.exp(-.5*((xx-dx)**2+(yy-dy)**2)/s**2)+b+g*xx+h*yy-patch).ravel()
        seed=[0,0,2.25,im[iy,ix]-sky,sky,0,0]
        dx,dy,s,A,*_=least_squares(model,seed).x
        if np.hypot(dx,dy)>2 or s<1.4 or s>5 or A<5*noise:continue
        matches.append(dict(id=n,x=x[n],y=y[n],dx=ix+dx-x[n],dy=iy+dy-y[n],sigma=s,A=A))
    v=np.array([[q['dx'],q['dy']] for q in matches])
    mask=np.linalg.norm(v-np.median(v,axis=0),axis=1)<1
    off=np.median(v[mask],axis=0)
    for t,b in zip(matches,mask):t.update(keep=int(b))
    print(len(matches),mask.sum(),off,np.std(v[mask],axis=0))
    save('alignment.csv',matches)
    assert mask.sum()>=4
    return off

def run():
    with ThreadPoolExecutor(3) as pool:data=list(pool.map(get,targets))
    save('bands.csv',[j[0] for j in data])
    m,_,f,_,w=data[0]
    assert all(a['x']==m['x'] and a['y']==m['y'] for a,*_ in data)
    cont=np.nanmedian(np.concatenate([a[abs(wave-t['wave'])>10] for t,wave,a,*_ in data]),axis=0)
    c=np.array([m['x'],m['y']])+registration(cont,w)
    p=c-centerof(target,np.zeros(2))-[1.05,.2]
    B=spatial(p,f.shape[1:])
    assert np.allclose(centerof(target,p)+[1.05,.2],c)
    d=dict(center=c,cont=cont)
    for t,wave,a,v,w in data:
        k=t['line']
        fl=B@a.reshape(len(a),-1).T
        var=B.power(2)@v.reshape(len(a),-1).T
        weight=specweights(wave,targets[k])
        ii=weight!=0
        A=fl[:,ii]@weight[ii]
        e=np.sqrt(var[:,ii]@weight[ii]**2)
        d[k+'flux']=A
        d[k+'error']=e
        d[k+'spec']=fl[0]
        d[k+'stat']=var[0]
        d[k+'wave']=wave
        if k=='O3':
            d['primary']=np.tensordot(weight[ii],a[ii],axes=1).astype('f')
            ix,iy=np.rint(c).astype(int)
            assert ix>=25 and iy>=30
            d['around']=a[:,iy-30:iy+31,ix-25:ix+61]
        print(k,A[0],e[0],np.nanmedian(A[1:]),mad(A[1:],scale='normal',nan_policy='omit'),np.isfinite(A).sum(),flush=True)
    np.savez_compressed('reduction.npz',**d)
if __name__=='__main__':run()
