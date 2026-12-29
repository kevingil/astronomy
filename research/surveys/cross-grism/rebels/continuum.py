"""Forced, signed aperture fluxes and growth relative to empirical profiles."""
from injections import *
def loc(q):
    rows=[r for r in table('joint.csv') if r['id']==q]
    return np.mean([[float(t['ra']),float(t['dec'])] for t in rows],axis=0)
ra,dec=loc('3')
cosdec=np.cos(np.deg2rad(dec))
west=(ra-loc('0')[0])*cosdec*3600
north=(loc('0')[1]-dec)*3600
yy,xx=np.mgrid[-12:13,-12:13]*.2
sel=(np.hypot(xx,yy)>.85)&(np.hypot(xx,yy)<2.5)&(np.hypot(xx-west,yy-north)>.65)
xpos=np.r_[0,west,xx[sel]]
ypos=np.r_[0,north,yy[sel]]
def flux(m,u,v,scale):
    hs=int(np.ceil(.28/scale))+1
    j,i=np.mgrid[-hs:hs+1,-hs:hs+1]
    y=j[None,:,:]+np.rint(v).astype(int)[:,None,None]
    x=i[None,:,:]+np.rint(u).astype(int)[:,None,None]
    assert x.min()>=0 and y.min()>=0 and x.max()<m.shape[1] and y.max()<m.shape[0]
    f=m[y,x]
    a,b=x-u[:,None,None],y-v[:,None,None]
    weights=np.zeros((3,*x.shape))
    for dx in np.arange(-3,4)/7:
        for dy in np.arange(-3,4)/7:
            z=(a+dx)**2+(b+dy)**2
            weights[0]+=z<(.06/scale)**2
            weights[1]+=z<(.12/scale)**2
            weights[2]+=(z>=(.20/scale)**2)&(z<(.28/scale)**2)
    weights/=49
    f=np.where(weights.sum(axis=0)>0,f,0.)
    bg=np.sum(f*weights[2],axis=(1,2))/np.sum(weights[2],axis=(1,2))
    return np.sum(weights[:2]*(f-bg[:,None,None]),axis=(2,3))
def measure(t):
    name=t['obs_id']+'_i2d.fits'
    r=next(q for q in table('stamp.csv')+table('second-stamp.csv') if q['name']==name and q['trial']=='3')
    path=cache/(name+'-'+r['start']+'-'+r['n'])
    assert hashlib.sha256(path.read_bytes()).hexdigest()==r['sha']
    hdr=cache/(name+'-0-172800')
    assert hashlib.sha256(hdr.read_bytes()).hexdigest()==r['header']
    with hdr.open('rb') as f:
        fits.Header.fromfile(f)
        h=fits.Header.fromfile(f)
        first=(int(r['start'])-f.tell())//(4*h['NAXIS1'])
    assert h['BUNIT']=='MJy/sr'
    w=WCS(h).celestial
    u,v=w.all_world2pix(ra-xpos/(3600*cosdec),dec+ypos/3600,0)
    m=np.fromfile(path,dtype='>f4').reshape(-1,h['NAXIS1'])
    scale=3600*np.sqrt(abs(np.linalg.det(w.pixel_scale_matrix)))
    small,big=flux(m,u,v-first,scale)*h['PIXAR_SR']*1.e15
    base=dict(program=t['proposal_id'],band=t['filters'])
    refs=[]
    if t['filters']!='F090W':
        for star in models(next(q for q in table('cameras.csv')+table('second-cameras.csv') if q['name']==t['obs_id']+'_cat.ecsv')):
            im,x,y=reference(star)
            core,total=flux(im,np.array([x]),np.array([y]),scale)
            ratio=total[0]/core[0]
            print(base,star[6],ratio,np.isnan(im).sum(),flush=True)
            if not np.isfinite(ratio) or ratio<=0:continue
            refs.append(dict(**base,id=star[6],ratio=ratio))
    out=[]
    for r in refs:
        val=big-r['ratio']*small
        bg=val[2:]
        r.update(excess=val[0]-np.nanmedian(bg),contrast=(val[0]-np.nanmedian(bg))/mad(bg,scale='normal',nan_policy='omit'))
    for label,val in [('inner',small),('outer',big)]+([('excess',big-np.median([r['ratio'] for r in refs])*small)] if refs else []):
        for i,peak in enumerate(['north','south']):
            bg=val[2:];bg=bg[np.isfinite(bg)]
            med=np.median(bg)
            sig=mad(bg,scale='normal')
            out.append(dict(**base,peak=peak,stat=label,flux=val[i]-med,scatter=sig,contrast=(val[i]-med)/sig,controls=len(bg),higher=np.sum(bg>=val[i])))
    sky=[dict(**base,west=x,north=y,inner=a,outer=b) for x,y,a,b in zip(xpos,ypos,small,big)]
    return out,refs,sky
if __name__=='__main__':
    results=[measure(t) for t in table('pair.csv') if t['instrument_name']=='NIRCAM/IMAGE' and t['filters'] in ['F090W','F150W','F200W']]
    for idx,label in enumerate(['continuum','growth','apertures']):store(label+'.csv',[r for entry in results for r in entry[idx]])
