from knots import *
from scipy.ndimage import gaussian_filter1d
from track import fit,samples,lines
def measure():
    d=np.load(cache/'knots-NE.npz')['d']
    result=[]
    for j,idx in enumerate(ids):
        for stage,p in [('first',d[:2]),('later',d[2:]),('both',d)]:
            for k,width in enumerate(['.30','.43','local']):
                f=np.mean(p[:,j,k],axis=0)
                for name in ['O2','Hb','O3','Ne3']:
                    spec=np.interp(samples+lines[name]*1.431,wave,f)
                    v,w,r,area,amp,rms,level=fit(spec,name)
                    result.append(dict(id=idx,stage=stage,width=width,line=name,v=v,w=w,area=area,ratio=r,amp=amp,rms=rms,level=level))
    save('extraction.csv',result)
if __name__=='__main__':measure()
