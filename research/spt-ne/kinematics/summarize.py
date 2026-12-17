from line226 import *
def shapes():
    d=np.load('maps.npz')
    y,x=np.mgrid[-15:16,-20:16]*.2
    rows=[]
    for name,J in [('early',[0,1]),('late',[2,3]),('all',range(4))]:
        for k in lines:
            z=np.mean([d[f'{j}{k}red'] for j in J],axis=0)
            for lim in [1.,1.2,1.45]:
                for ell in (False,True):
                    q=fit(x,y,z,lim,ell=ell)
                    rows.append(dict(group=name,k=k,lim=lim,ell=int(ell),**q))
    return rows
if __name__=='__main__':
    a=shapes()
    save('shape.csv',a)
    for t in a:
        if t['lim']==1.2 and t['ell']==1:print(t['group'],t['k'],*(round(float(t[k]),3) for k in ['west','north','major','minor','amp','scatter','bound']))
