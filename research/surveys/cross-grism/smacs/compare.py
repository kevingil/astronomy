from geometry import *
def verify(axis):
    src=next(t for t in select(groups['early']) if t['grism'][-1]==axis)
    t=products[src['name'].replace('_bsub','_cal')]
    raw,row=part(t,0,6300000)
    with fits.open(io.BytesIO(raw),lazy_load_hdus=True) as f:
        h=f[1].header
        assert f[1].name=='SCI' and f[4].name=='WAVELENGTH'
        a=f[4].data
        x,y=h['SRCXPOS'],h['SRCYPOS']
        xx,yy=wcs(src).all_world2pix(h['SRCRA'],h['SRCDEC'],0)
        pix=np.nanmedian(a,axis=0 if axis=='R' else 1)
        indices=np.arange(len(pix))+h['SLTSTRT1' if axis=='R' else 'SLTSTRT2']-1
        lam=np.linspace(3.7,5.2,3001)
        dx,dy=displacement(np.full_like(lam,x),np.full_like(lam,y),lam,axis)
        xp=x+dx if axis=='R' else y+dy
        prediction=np.interp(indices,xp,lam)
        delta=1000*(pix-prediction)
        mask=(pix>3.91)&(pix<4.96)&np.isfinite(pix)
        print(axis,h['SOURCEID'],len(pix),x-xx,y-yy,np.nanpercentile(delta[mask],[0,50,100]),flush=True)
        row.update(source=h['SOURCEID'],axis=axis,channels=mask.sum(),median_nm=np.median(delta[mask]),max_nm=max(abs(delta[mask])),error_pix=np.hypot(x-xx,y-yy))
        return row
if __name__=='__main__':store('calibration.csv',[verify(a) for a in 'RC'])
