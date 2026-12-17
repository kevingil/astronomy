from maps import *
def reduce():
    d={}
    for t in read('bands.csv'):
        with np.load(t['filter_name']+'.npz') as z:
            for k in z:
                v=z[k]
                if v.ndim==2 and k!='cd':
                    n=26 if k=='t' else 13
                    i=len(v)//2
                    v=v[i-n:i+n+1,i-n:i+n+1]
                d[t['filter_name']+'-'+k]=v
    return d
if __name__=='__main__':np.savez_compressed('small.npz',**reduce())
