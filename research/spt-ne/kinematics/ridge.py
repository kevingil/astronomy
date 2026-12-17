from panels import *
def ridge():
    a=np.load('visits.npz')
    vis=read('visits.csv')
    out=[]
    imgs=np.load('more.npz')
    field=np.load('maps.npz')
    for group,indices,j in [('A',range(0,11,2),[0,1]),('B',range(1,11,2),[2,3])]:
        sub=np.mean([a[vis[i]['oid']] for i in indices],axis=0)
        fg=np.mean([imgs[f'{n}fg'] for n in j],axis=0)
        bg=np.mean([field[f'{n}O3red'] for n in j],axis=0)
        dx,dy=[float(vis[0][k]) for k in ('dx','dy')]
        z=gaussian_filter(sub,.78)-gaussian_filter(sub,2.4)
        for i in range(11,47,2):
            p=int(40-(i-40)*.38)
            l=np.argmax(z[p-3:p+4,i])+p-3
            x,y=(i-40-dx)/10,(l-40-dy)/10
            def interp(b):
                return map_coordinates(b,[[y*5+15],[x*5+20]],order=1)[0]
            out.append(dict(group=group,west=x,north=y,edge=int(abs(l-p)==3),ridge=z[l,i],flux=sub[l,i],fg=interp(fg),O3=interp(bg)))
    return out
def maxima():
    a=np.load('visits.npz')
    vis=read('visits.csv')
    out=[]
    for name,idx in [('A',range(0,11,2)),('B',range(1,11,2)),('VIS',[11])]:
        d=np.mean([a[vis[i]['oid']] for i in idx],axis=0)
        dx,dy=[float(vis[idx[0]][k]) for k in ('dx','dy')]
        for s in [.7,1.2,2.]:
            b=gaussian_filter(d,s)
            y,x=np.where(maximum_filter(b,5)==b)
            x,y=(x-40-dx)*.1,(y-40-dy)*.1
            r=np.hypot(x-u,y-v)
            i=np.argmin(r)
            out.append(dict(group=name,s=s,west=x[i],north=y[i],dist=r[i]))
    return out
if __name__=='__main__':
    save('ridge.csv',ridge())
    save('maxima.csv',maxima())
