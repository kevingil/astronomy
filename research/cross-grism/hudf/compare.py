from geometry import *
def verify(axis):
    src=next(t for t in select(groups['early']) if t['module']+t['grism'][-1]==axis)
    t=products[src['name'].replace('_bsub','_cal')]
    raw,row=part(t,0,6300000)
    with fits.open(io.BytesIO(raw),lazy_load_hdus=True) as f:
        candidates=[]
        for j in range(1,300,7):
            try:
                h=f[j].header
                assert f[j].name=='SCI' and f[j+3].name=='WAVELENGTH'
                a=f[j+3].data
                if h['SPORDER']==1:
                    candidates.append((int(np.sum((a>2.5)&(a<3.1))),j))
                if candidates and max(candidates)[0]>=8000:break
            except (IndexError,TypeError,ValueError):break
        _,idx=max(candidates)
        h=f[idx].header
        assert f[1].name=='SCI' and f[4].name=='WAVELENGTH'
        a=f[idx+3].data
        x,y=h['SRCXPOS'],h['SRCYPOS']
        xx,yy=wcs(src).all_world2pix(h['SRCRA'],h['SRCDEC'],0)
        pix=np.nanmedian(a,axis=0 if axis[-1]=='R' else 1)
        indices=np.arange(len(pix))+h['SLTSTRT1' if axis[-1]=='R' else 'SLTSTRT2']-1
        lam=np.linspace(2.0,3.6,3001)
        dx,dy=displacement(np.full_like(lam,x),np.full_like(lam,y),lam,axis)
        xp=x+dx if axis[-1]=='R' else y+dy
        o=np.argsort(xp);prediction=np.interp(indices,xp[o],lam[o])
        delta=1000*(pix-prediction)
        mask=(pix>2.5)&(pix<3.1)&np.isfinite(pix)
        print(axis,h['SOURCEID'],len(pix),x-xx,y-yy,np.nanpercentile(delta[mask],[0,50,100]),flush=True)
        row.update(source=h['SOURCEID'],axis=axis,channels=mask.sum(),median_nm=np.median(delta[mask]),max_nm=max(abs(delta[mask])),error_pix=np.hypot(x-xx,y-yy))
        return row
if __name__=='__main__':store('calibration.csv',[verify(a) for a in params])
