"""Exploratory neighborhood masking and registration checks, including NISP."""
from predict import *
def run(band,mask,shift=0.):
    u,v,d=native('star' if band=='VIS' else band)
    if band=='VIS':fwhm=float(read('vis-star.csv')[0]['fwhm'])
    else:fwhm=.35
    sig=np.sqrt(fwhm**2-.102**2)/2.35482
    z=coadd('f200lp')
    u,v,d=native(band)
    (dx,dy),corr=registration(u,v,d,z,sig)
    u+=dx;v+=dy
    ox,oy=-.006,.182+shift
    theta=np.deg2rad(166+90)
    def patch(xx,yy,injection=0):
        sel=(u-xx)**2+(v-yy)**2<.65**2
        aa,bb=u[sel]-xx,v[sel]-yy
        n=int(round(280+xx/.025));m=int(round(280+yy/.025))
        part=z[m-46:m+47,n-46:n+47].copy()
        i,j=np.indices(part.shape)
        part[np.hypot((j-46+n-280)*.025-xx,(i-46+m-280)*.025-yy)<mask]=sky
        h=map_coordinates(gaussian_filter(part,sig/.025),[280+v[sel]/.025-m+46,280+u[sel]/.025-n+46],order=1)
        coords=np.column_stack([np.ones_like(aa),aa,bb,h])
        p=aa*np.cos(theta)+bb*np.sin(theta)
        q=-aa*np.sin(theta)+bb*np.cos(theta)
        def prof(ma,mi):return np.exp(-.5*(2.35482**2)*(p*p/(ma**2-.102**2+fwhm**2)+q*q/(mi**2-.102**2+fwhm**2)))
        e,pt=prof(.304,.149),prof(.102,.102)
        z1=d[sel]+pt*injection/pt.sum()
        def fit(t):
            a=np.column_stack([coords,t])
            p=np.linalg.lstsq(a,z1,rcond=None)[0]
            r=z1-a@p
            return p[-1]*t.sum(),r@r
        fe,re=fit(e)
        fp,rp=fit(pt)
        return fe,rp-re
    sky=np.nanmedian(z)
    amp,delta=patch(ox,oy)
    peers=[(ox+.72*i,oy+.72*j) for i in range(-8,9) for j in range(-8,9) if np.hypot(i,j)>2]
    other=np.array([patch(px,py)[0] for px,py in peers])
    gains=np.array([patch(px,py,amp)[1] for px,py in peers])
    return dict(band=band,mask=mask,shift=shift,dx=dx,dy=dy,corr=corr,flux=amp,scatter=mad(other,scale='normal'),ratio=amp/mad(other,scale='normal'),above=sum(other>=amp),gain=delta,gain_above=sum(gains>=delta),total=len(peers))
if __name__=='__main__':
    tab=[run('VIS',radius) for radius in [.2,.25,.285,.32,.36]]
    tab.extend(run('VIS',.285,z) for z in [-.05,.05])
    tab.extend(run(band,.285) for band in ['Y','J','H'])
    save('sensitivity.csv',tab)
    for t in tab:print(t['band'],t['mask'],t['shift'],round(t['corr'],3),round(t['ratio'],2),t['above'],t['gain_above'])
