"""Test the fixed F200LP profile in Euclid VIS pixels."""
from light import *
from psf import xs,ys
from scipy.optimize import least_squares
def fitimage(x,y,m,x0,y0,radius,kind):
    r=np.hypot(x-x0,y-y0)
    q=r<radius
    u=x[q]-x0;v=y[q]-y0
    h=m[q]; h=(h-np.median(h))/(np.max(h)-np.median(h))
    def res(p):
        dx,dy,s1,s2,phi,amp,b,t1,t2=p
        a=(u-dx)*np.cos(phi)+(v-dy)*np.sin(phi)
        b1=-(u-dx)*np.sin(phi)+(v-dy)*np.cos(phi)
        dist=(a/s1)**2+(b1/s2)**2
        prof=np.exp(-dist*.5) if kind=='gauss' else (1+dist*(2**.4-1)/1.38629436)**(-2.5)
        return amp*prof+b+t1*u+t2*v-h
    t=least_squares(res,[0,0,.09,.08,.4,1,0,0,0],bounds=([-.4,-.4,.025,.025,-5,0,-2,-2,-2],[.4,.4,1.4,1.4,5,3,2,2,2]),loss='soft_l1',f_scale=.09)
    dx,dy,u1,v1,th=t.x[:5]
    if u1<v1:u1,v1,th=v1,u1,th+np.pi/2
    return dict(dx=dx,dy=dy,major=2.35482*u1,minor=2.35482*v1,pa=(np.degrees(th)-90)%180,fwhm=2.35482*np.sqrt(u1*v1),rms=np.std(t.fun),bound=int(np.any(t.active_mask)))
def native(band):
    path=dest/(band+'.fits')
    t=next(t for t in read('euclid-tiles.csv')+read('wide-star.csv') if t['band']==band)
    assert hashlib.sha256(path.read_bytes()).hexdigest()==t['cutout']
    data,h=fits.getdata(path,header=True)
    yy,xx=np.indices(data.shape)
    ra,dec=WCS(h).all_pix2world(xx,yy,0)
    return (a-ra)*3600*c,(dec-b)*3600,data
def registration(u,v,m,z,sig):
    sel=(np.hypot(u,v)>1.2)&(np.hypot(u,v)<6.3)
    vis=np.clip(norm(m),-3,12)[sel]
    dr=np.clip(norm(smooth(z,sig/.025)),-3,12)
    def score(p):
        h=map_coordinates(dr,[280+(v[sel]+p[1])/.025,280+(u[sel]+p[0])/.025],order=1)
        return -np.corrcoef(h,vis)[0,1]
    best=minimize(score,[0,0],bounds=[(-.35,.35)]*2)
    return best.x,-best.fun
def go():
    for s in Path('prediction.sha256').read_text().splitlines():
        h,n=s.split('  ');assert hashlib.sha256(Path(n).read_bytes()).hexdigest()==h
    u,v,d=native('star')
    r=fitimage(u,v,d,xs,ys,.48,'gauss')
    assert not r['bound']
    save('vis-star.csv',[r])
    fwhm=r['fwhm']
    sig=np.sqrt(fwhm**2-.102**2)/2.35482
    z=coadd('f200lp')
    u,v,d=native('VIS')
    (dx,dy),corr=registration(u,v,d,z,sig)
    print(r,dx,dy,corr)
    u+=dx;v+=dy
    ox,oy=-.006,.182
    # Mask the inner HST knot out of the arc template at the combined center.
    H=z.copy()
    H[np.hypot(x-ox,y-oy)<.285]=np.nanmedian(z)
    sm=gaussian_filter(H,sig/.025)
    hst=map_coordinates(sm,[280+v/.025,280+u/.025],order=1,cval=np.nan)
    def design(x0,y0):
        sel=(u-x0)**2+(v-y0)**2<.65**2
        aa,bb=u[sel]-x0,v[sel]-y0
        mat=np.stack([np.ones_like(aa),aa,bb,hst[sel]],axis=1)
        return mat,aa,bb,sel
    theta=np.deg2rad(166+90)
    def template(aa,bb,major,minor):
        p=aa*np.cos(theta)+bb*np.sin(theta)
        q=-aa*np.sin(theta)+bb*np.cos(theta)
        return np.exp(-.5*(2.35482**2)*(p*p/(major**2-.102**2+fwhm**2)+q*q/(minor**2-.102**2+fwhm**2)))
    def fitin(x0,y0,strength):
        mat,aa,bb,sel=design(x0,y0)
        e=template(aa,bb,.304,.149)
        pt=template(aa,bb,.102,.102)
        observed=d[sel]+pt*strength/pt.sum()
        def fit(profile):
            model=np.column_stack([mat,profile])
            p=np.linalg.lstsq(model,observed,rcond=None)[0]
            res=observed-model@p
            return p[-1],res
        h,r=fit(e);s,t=fit(pt)
        return dict(west=x0,north=y0,amplitude=h,point=s,flux=h*e.sum(),gain=t@t-r@r),sel,r,t
    row,sel,r,t=fitin(ox,oy,0)
    peers=[]
    for i in range(-8,9):
        for j in range(-8,9):
            if np.hypot(i,j)<=2:continue
            xx,yy=ox+.72*i,oy+.72*j
            # Subtract the template light in neighboring real patches. All have the same fractional offset up to sampling.
            peer=fitin(xx,yy,0)[0]
            peer.update(injected_gain=fitin(xx,yy,row['flux'])[0]['gain'])
            peers.append(peer)
    vals=np.array([t['amplitude'] for t in peers])
    row.update(dx=dx,dy=dy,corr=corr,scatter=mad(vals,scale='normal'),blank_above=np.sum(vals>=row['amplitude']),gain_above=sum(t['injected_gain']>=row['gain'] for t in peers),total=len(peers))
    print(row)
    save('prediction.csv',[row])
    save('vis-controls.csv',peers)
    fig,panels=plt.subplots(1,4,figsize=(13,3.5),layout='constrained')
    point=d.copy();point[sel]=t
    ext=d.copy();ext[sel]=r
    for panel,m,title in zip(panels,[hst,d,point,ext],['Masked HST template','Euclid VIS','Point residual','Extended residual']):
        scatter=mad(m.ravel(),scale='normal',nan_policy='omit')
        panel.pcolormesh(u,v,np.arcsinh((m-np.nanmedian(m))/scatter),shading='nearest',cmap='gray',vmin=-2,vmax=3.6)
        panel.add_patch(plt.Circle((ox,oy),.24,fill=False,ec='orange'))
        panel.set(xlim=(-1.2,1.2),ylim=(-1,1.4),xlabel='West (arcsec)',title=title,aspect='equal')
    panels[0].set_ylabel('North (arcsec)')
    fig.savefig('prediction.png',dpi=110)
if __name__=='__main__':go()
