from pilot import *
from scipy.ndimage import minimum_filter
rows=[]
for r in select(['02101','09101'])[::4]:
    raw,row=part(products[r['name']],int(r['offset'])+8192*800,8192*300)
    d=np.frombuffer(raw,dtype='>f4').reshape(-1,2048)
    s=np.load(folder/(r['name']+'.npy'))[800:1100]
    bad=(~np.isfinite(d))|(d==0)
    near=minimum_filter(~bad,size=5)==0
    print(row['name'],np.nanpercentile(d,[0,.01,.1,10,50,90,99.9,100]))
    row.update(missing=bad.mean(),near=near.mean(),low=(s<-5).sum(),low_near=near[s<-5].mean(),high=(s>5).sum(),high_near=near[s>5].mean())
    print(list(row.values())[5:])
    rows.append(row)
store('pixels.csv',rows)
