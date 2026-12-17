from direct import *
from scipy.ndimage import gaussian_filter1d,median_filter,maximum_filter1d
from scipy.stats import median_abs_deviation as mad
def measure():
    c=read('distance.csv')[0]
    vpos=[r for r in read('direct-fit.csv') if r['band']=='VIS']
    pixels=np.array([uv.w.all_world2pix(float(t['ra']),float(t['dec']),0) for t in [c]+vpos])
    centers=np.vstack([pixels[0],np.median(pixels[1:],axis=0)])
    shifts=read('position.csv')
    reg=read('registration.csv')
    out=[]
    for b in uv.bands:
        for j in range(4):
            v,a,xy=uv.grid.load(j,b)
            pos=xy+2*(centers-70)+np.array([float(shifts[j][k]) for k in ['xshift','yshift']])/.2
            y,x=np.mgrid[-9:10,-9:10]
            ix,iy=x+round(pos[0,0]),y+round(pos[0,1])
            use=(x*x+y*y<8**2)
            ix,iy=ix[use],iy[use]
            sig=np.median([float(t['muse_sig']) for t in reg if int(t['block'])==j and float(t['vis_sig'])<.38 and t['target']=='0'])*((b+112.5)/6982)**(-.2)
            k=np.rint((np.arange(b,b+225,1.25)-v[0])/1.25).astype(int)
            spectra=a[k][:,iy,ix]
            psfs=[np.exp(-.5*((ix-u)**2+(iy-w)**2)*.04/sig**2) for u,w in pos]
            A=np.column_stack([*psfs,np.ones(len(ix)),x[use],y[use]])
            good=np.all(np.isfinite(spectra),axis=0)
            coeff=np.linalg.pinv(A[good])@spectra[:,good].T
            for i,l in enumerate(k):
                out.append(dict(block=j,air=v[l],gas=coeff[0,i],bright=coeff[1,i],sigma=sig,valid=np.sum(good)))
        print(b,flush=True)
    save('component-spectra.csv',out)
def scan():
    raw=read('component-spectra.csv')
    out=[]
    l=np.array([3933.66,3968.47,4304.4,4101.74,4340.47,4861.33,5175.3,5892.9])
    z=np.r_[.431066,.61982536,np.arange(1000,5501)*.0002]
    for kind in ['bright','gas']:
        idx=np.rint((l[None,:]*(1+z[:,None])-4800)/1.25).astype(int)
        ix=idx.clip(0,3599)
        ok=(idx>14)&(idx<3585)&((idx<762)|(idx>972))
        counts=ok.sum(axis=1)
        flux=np.array([[float(r[kind]) for r in raw if int(r['block'])==j] for j in range(4)])
        a=gaussian_filter1d(flux,16,axis=1)-gaussian_filter1d(flux,2.8,axis=1)
        s=1.4826*median_filter(abs(a),size=(1,121))
        scaled=a/np.maximum(s,.3*np.median(s))
        byline=np.clip(scaled[:,ix],-5,5)*ok
        score=np.sum(byline,axis=2)/np.sqrt(np.maximum(counts,1))
        early,late=[np.sum(v,axis=0)/np.sqrt(2) for v in (score[:2],score[2:])]
        cand=np.where((early==maximum_filter1d(early,51))&(counts>=4)&(np.arange(len(z))>=2))[0]
        keep=[]
        for i in cand[np.argsort(-early[cand])]:
            if all(abs(z[i]-z[k])>=.005 for k in keep):keep.append(i)
            if len(keep)==10:break
        for i in [0,1]+keep:
            out.append(dict(component=kind,z=z[i],early=early[i],late=late[i],groups=counts[i],early_lines=' '.join('%.2f'%x for x in byline[:2,i].mean(axis=0)),late_lines=' '.join('%.2f'%x for x in byline[2:,i].mean(axis=0))))
    save('absorption.csv',out)
if __name__=='__main__':
    if not Path('component-spectra.csv').exists():measure()
    scan()
