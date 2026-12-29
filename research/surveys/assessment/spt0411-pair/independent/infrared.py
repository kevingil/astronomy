"""NISP combined extraction screen. Run offline from the two exported tables."""
import numpy as np
import csv
from pathlib import Path
LINES={'SIIIa':9071.1,'SIIIb':9533.2,'Pa_delta':10052.2,'HeI':10833.3,'Pa_gamma':10941.1,'Pa_beta':12821.6}
def write(n,data):
 with open(n,'w') as f:
  w=csv.DictWriter(f,list(data[0]),lineterminator='\n')
  w.writeheader(); w.writerows(data)
def read(k):
 data=np.genfromtxt(k+'.csv',delimiter=',',names=True)
 return [data[f] for f in data.dtype.names]
def fit(d,w,strict=False):
 x,y,m,q,v,n=d
 use=(v>0)&(n>=1)&np.isfinite(v+y)&((m.astype(int)&1)==0)&(abs(x-w)<=200)
 if strict:use &= ((m.astype(int)&(4+8+16+32+64))==0)
 a=x[use]-w
 if (sum(abs(a)<=27)<3 or sum(a<-60)<5 or sum(a>60)<5):return None
 A=np.array([np.exp(-.5*(a/20)**2),np.ones(len(a)),a/200]).T
 wt=1/v[use]
 cov=np.linalg.inv(A.T@(wt[:,None]*A))
 beta=cov@(A.T@(wt*y[use]))
 err=np.sqrt(cov[0,0])
 chisq=np.sum(wt*(A@beta-y[use])**2)/(len(a)-3)
 return np.array([beta[0],err,beta[0]/err,chisq])
def workflow():
 result=[]
 for tag in ['deep','wide']:
  d=read(tag);x,y,m,q,v,n=d
  for mask in ['base','strict']:
   def measure(w):return fit(d,w,mask=='strict')
   offsets=np.arange(-40,41,2)
   scores=np.array([t[2] if (t:=measure(w)) is not None else np.nan for w in x])
   # At fixed grid positions, compare to other grid positions. Bins are correlated.
   controls=scores[np.isfinite(scores)]
   print(tag,mask,len(controls),'centers, median and 95th percentiles',np.percentile(controls,[50,95]))
   for z in [.32046,.424]:
    for name,rest in LINES.items():
     w=rest*(1+z)
     at=measure(w)
     peaks=[(t[2],offset) for offset in offsets if (t:=measure(w+offset)) is not None]
     best,offset=max(peaks,default=(np.nan,np.nan))
     amp,error,snr,chi=at if at is not None else (np.nan,)*4
     fraction=np.mean(controls>=snr) if at is not None else np.nan
     result.append(dict(dataset=tag,mask=mask,z=z,line=name,center_A=round(w,3),amplitude=amp,formal_error=error,ratio=snr,chi2_red=chi,grid_fraction_ge=fraction,best_ratio=best,offset_A=offset))
     if mask=='base':print(z,name,'%.1f  %.2f  %.3f  %.2f  %s'%(w,snr,fraction,best,offset))
 write('line_check.csv',result)
if __name__=='__main__':workflow()
