from scan import *
import pilot
import scan
scan.groups["pilot-early"]=groups["early"]
scan.folder=pilot.folder
from collections import Counter
if __name__=='__main__':
    out=[]
    for axis in 'RC':
        d=stack('pilot-early',axis)
        print(axis,np.percentile(d,[0,.1,5,50,95,99.9,100]))
        for sgn in [1,-1]:
            g=sgn*d
            y,x=np.where((g>=4)&(g==maximum_filter(g,5)))
            print(sgn,len(x),Counter(x//128).most_common(4),Counter(y//128).most_common(4))
            print('position',np.percentile(x,[1,10,50,90,99]),np.percentile(y,[1,10,50,90,99]))
            for i in range(16):
                for j in range(16):
                    m=(x//128==j)&(y//128==i)
                    out.append(dict(axis=axis,sign=sgn,row=i,column=j,peaks=int(m.sum()),area=128**2))
    store('density.csv',out)
