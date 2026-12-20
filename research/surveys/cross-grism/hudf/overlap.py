from geometry import *
def axis(t):return t['module']+t['grism'][-1]
def test(r,wave,x,y):
    u,v=displacement(x,y,wave,axis(r))
    return (x+u>35)&(x+u<2013)&(y+v>35)&(y+v<2013)
if __name__=='__main__':
    tables=[]
    y,x=np.mgrid[-4500:4501:30,-4500:4501:30]
    ra,dec=53.159769-x*.063/3599, -27.783219+y*.063/3600
    for t in records:
        t['xy']=wcs(t).all_world2pix(ra,dec,0,quiet=True)
    for wave in [2.56,2.8,3.1]:
        masks=[]
        for stage,visits in groups.items():
            for visit in visits:
                mask=np.zeros(ra.shape,dtype='int')
                for r in select([visit]):
                    mask+=test(r,wave,*r['xy'])&test(r,wave*4862.68/5008.24,*r['xy'])
                masks.append(mask)
        for cut in [2,3,4]:
            a,b,c,d=[m>=cut for m in masks]
            area=(30*.063/60)**2/np.cos(np.deg2rad(27.78))
            for name,m in [('first',a&b),('second',c&d),('all',a&b&c&d),('bothaxes',(a|c)&(b|d))]:
                tables.append(dict(group=name,wave=wave,coverage=cut,n=m.sum(),area=m.sum()*area))
                if cut==3:print(name,wave,round(m.sum()*area,3))
    store('coverage.csv',tables)
