"""Compare the optical extent to star 2357 and test local blank apertures."""
from light import *
from scipy.optimize import least_squares
from scipy.ndimage import map_coordinates
def star():
    t=next(r for r in read('catalog.csv') if r['label']=='864' and 'point' in r['product'])
    f=np.load(next(dest.glob('*f200lp*dr?.fits.npz')))
    w=WCS(fits.Header.fromstring(f['h'].item())).celestial
    u,v=w.all_world2pix(float(t['ra'])-x/3600/c,float(t['dec'])+y/3600,0)
    return map_coordinates(f['m'],[v-float(f['y']),u-float(f['x'])],order=1,cval=np.nan)
def fit(d,u,v,radius,profile=None):
    use=(np.hypot(u,v)<radius)&np.isfinite(d)
    a,b=u[use],v[use]
    sky=np.nanmedian(d)
    noise=mad(d.ravel(),nan_policy='omit',scale='normal')
    amp=np.nanmax(smooth(d,1)[use])-sky
    z=(d[use]-sky)/amp
    def res(p):
        dx,dy,s1,s2,th,h,bg,m,n=p
        if profile is not None:s1,s2,th=profile
        f=(a-dx)*np.cos(th)+(b-dy)*np.sin(th)
        g=-(a-dx)*np.sin(th)+(b-dy)*np.cos(th)
        return h*np.exp(-.5*((f/s1)**2+(g/s2)**2))+bg+m*a+n*b-z
    opt=least_squares(res,[0,0,.09,.06,1.,1,0,0,0],bounds=([-.09,-.09,.022,.022,-4,0,-3,-6,-6],[.09,.09,.25,.25,4,5,3,6,6]),loss='soft_l1',f_scale=max(.06,noise/amp))
    dx,dy,s1,s2,th,h,bg,m,n=opt.x
    if profile is not None:s1,s2,th=profile
    if s1<s2:s1,s2,th=s2,s1,th+np.pi/2
    return dict(dx=dx,dy=dy,major=2.35482*s1,minor=2.35482*s2,pa=(-90+np.degrees(th))%180,height=h*amp,bound=int(np.any(opt.active_mask)),cost=opt.cost*amp**2,area=use.sum()),(s1,s2,th)
def main():
    fig,axes=plt.subplots(4,3,figsize=(9.1,11.5),layout='constrained')
    rows=[]
    controls=[]
    for i,(name,d) in enumerate([('Star 2357',star())]+[(t['time'],individual(t)) for t in read('independent.csv') if t['filter']=='F200LP']+[('Combined',coadd('f200lp'))]):
        if not i:dx=dy=0
        else:
            t=next(t for t in read('alignment.csv') if t['label']==name and t['band']=='F200LP')
            dx,dy=float(t['dx'])*.025,float(t['dy'])*.025+.175
        u=x-dx;v=y-dy
        for r in [.19,.225,.26]:
            q,g=fit(d,u,v,r)
            if not i:point=g
            p,_=fit(d,u,v,r,point)
            rows.append(dict(name=name,r=r,**q,point_cost=p['cost']))
            if r==.225:
                ax=axes[i]
                for panel,res,h,title in zip(ax,[None,p,q],[None,point,g],['Light','Point residual','Extended residual']):
                    z=(d-np.nanmedian(d))/q['height']
                    if res:
                        s1,s2,theta=h
                        aa=(u-res['dx'])*np.cos(theta)+(v-res['dy'])*np.sin(theta)
                        bb=-(u-res['dx'])*np.sin(theta)+(v-res['dy'])*np.cos(theta)
                        z-=res['height']/q['height']*np.exp(-.5*((aa/s1)**2+(bb/s2)**2))
                    panel.imshow(smooth(z,1),origin='lower',extent=np.array([-7.0125,7.0125]*2)-[dx,dx,dy,dy],cmap='coolwarm',vmin=-.75,vmax=.75)
                    panel.set(xlim=(-.31,.31),ylim=(-.31,.31))
                    if i==0:panel.set_title(title)
                ax[0].set_ylabel(name)
        if not i:continue
        r=np.hypot(u,v)
        positions=[(0.,0.)]+[(i*.5,k*.5) for i in range(-11,12) for k in range(-11,12) if np.hypot(i,k)>2]
        values=[]
        for ix,iy in positions:
            xx,yy=round(280+(dx+ix)*40),round(280+(dy+iy)*40)
            part=d[yy-12:yy+13,xx-12:xx+13]
            dist=np.hypot(*np.mgrid[-12:13,-12:13])*.025
            core=part[dist<.135]
            if np.isfinite(core).mean()<.88:continue
            sky=np.nanmedian(part[(dist>.18)&(dist<.3)])
            flux=(np.nanmean(core)-sky)*len(core)*(.025/.04)**2
            values.append(dict(name=name,west=ix,north=iy,flux=flux))
        controls.extend(values)
        w=np.array([r['flux'] for r in values])
        assert values[0]['west']==values[0]['north']==0
        print(name,w[0],mad(w,scale='normal'),sum(w>=w[0]),len(w))
    save('shape.csv',rows)
    save('controls.csv',controls)
    fig.savefig('shape.png',dpi=110)
if __name__=='__main__':main()
