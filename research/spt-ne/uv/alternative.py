"""Test the known z ~0.431 oxygen complex at the only positive UV repeat."""
from display import *
from fit import fit
def get(t,b,j):
    v,a,xy=load(j,b)
    cx,cy=xy+[2*(int(t['j'])-70),2*(int(t['i'])-70)]
    y,x=np.indices(a.shape[1:])
    return v,extract(v,a,(x-cx)*.2,(y-cy)*.2,0,0)
if __name__=='__main__':
    t=next(q for q in read('results.csv') if q['sign']==q['repeat']=='1')
    transitions={'NeV3346':3345.82,'NeV3426':3425.86,'OII':3727.42,'NeIII':3868.76,'Hg':4340.47,'OIII4363':4363.21,'HeII':4685.68,'Hb':4861.33,'OIII4959':4958.91,'OIII5007':5006.84}
    rows=[]
    for name,line in transitions.items():
        expected=line*1.4312
        if expected<4785:continue
        b=min(bands,key=lambda a:abs(a+112.5-expected))
        for j in range(4):
            v,f=get(t,b,j)
            if not np.all(np.isfinite(f[abs(v-expected)<15])):continue
            mu,s,flux,snr=fit(v,f,expected)
            rows.append(dict(name=name,block=j,rest=line,mu=mu,z=mu/line-1,width=s,flux=flux,contrast=snr))
    save('alternative.csv',rows)
