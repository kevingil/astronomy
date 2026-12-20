from shape import *
import shape
def raw(j):
    f=np.load(dest/f'native-{j}.npz')
    x,y,v,d=[f[n] for n in ['x','y','v','d']]
    assert hashlib.sha256(d.tobytes()).hexdigest()==next(t for t in read('native.csv') if int(t['j'])==j)['science']
    use=(v<6669)|((v>6800)&(v<6825))
    b,a=np.polyfit(v[use]-6730,d[use].reshape(use.sum(),-1),1).reshape(2,*x.shape)
    sub=d-a-b*(v[:,None,None]-6730)
    images={name:sub[(v>l)&(v<r)].mean(axis=0) for name,l,r in [('blue',6686,6699),('red',6764,6778)]}
    for name in ['Hα','[N II]']:
        vel=(v/lines[name]/(1+Z)-1)*299792.458
        images[name]=sub[abs(vel-200)<110].sum(axis=0)
    return x,y,v,d,images
def measure():
    result=[]
    for j in narrow:
        shape.X,shape.Y,v,d,m=raw(j)
        for name,img in m.items():
            a,b=(0,0) if name in ('blue','red') else (ax,ay)
            for r in [.21,.30,.40]:
                for deg in [1,2]:
                    result.append(dict(j=j,line=name,**fit(img,a,b,r,deg)))
    save('native-shape.csv',result)
if __name__=='__main__':measure()
