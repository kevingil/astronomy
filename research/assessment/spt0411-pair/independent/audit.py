"""Cross-check how the apparent Euclid lines depend on individual pointings."""
from infrared import read,fit,write,LINES
import numpy as np
import csv
def check():
 rows=list(csv.DictReader(open("dithers.csv")))
 sets=[{r['pointing'] for r in rows if r['dataset']==k} for k in ('deep','wide')]
 assert [len(g) for g in sets]==[40,3] and not sets[0]&sets[1]
 out=[]
 for tag in ['deep','wide']:
  d=read(tag)
  for name,rest in LINES.items():
   group=[r for r in rows if r['line']==name and r['dataset']==tag and np.isfinite(float(r['amp']))]
   if len(group)<2:continue
   flux=np.array([float(r['amp']) for r in group])
   error=np.array([float(r['error']) for r in group])
   wt=error**-2
   valid=(np.abs(d[0]-1.32046*rest)<27)
   omit=(np.sum(wt*flux)-wt*flux)/np.sqrt(wt.sum()-wt)
   out.append(dict(dataset=tag,line=name,usable=len(group),positive=sum(flux>0),strongest_pointing=group[np.argmax(flux/error)]['pointing'],combined_ratio=np.dot(wt,flux)/np.sqrt(wt.sum()),drop_strongest_ratio=omit[np.argmax(flux/error)],central_flags=' '.join(map(str,d[2][valid].astype(int)))))
 write('robustness.csv',out)
 for r in out:print(*[r[k] for k in ['dataset','line','usable','positive','strongest_pointing']],round(r['combined_ratio'],2),round(r['drop_strongest_ratio'],2))
if __name__=='__main__':check()
