from geometry import *
def inside(t,x,y,l):
    a,b=displacement(x,y,l,axis(t))
    return (x>0)&(y>0)&(x<2047)&(y<2047)&(x+a>35)&(x+a<2012)&(y+b>35)&(y+b<2012)
if __name__=='__main__':
    y,x=np.mgrid[-2700:2701:35,-3900:3901:35]
    ra,dec=39.97931958333333-x*.063/3600,-1.60071944444+y*.063/3600
    for r in records:r['xy']=wcs(r).all_world2pix(ra,dec,0,quiet=True)
    rows=[]
    for band,ha,l in [('F300M','F410M',v) for v in [2.99,3.075,3.14]]+[('F335M','F410M',3.228),('F335M','F460M',3.45),('F335M','F460M',3.49)]:
        ar=[]
        for k in 'RC':
            ar.append(sum((inside(r,*r['xy'],l)&inside(r,*r['xy'],l*4960.295/5008.24)).astype(int) for r in pick(band,k)))
            ar.append(sum(inside(r,*r['xy'],l*6564.61/5008.24).astype(int) for r in pick(ha,k)))
        for cut in [1,2,3]:
            a,b,c,d=[v>=cut for v in ar]
            def area(m):return m.sum()*(35*.063/60)**2
            r=dict(oxygen=band,hydrogen=ha,wave=l,minimum=cut,oxygen_only=area(a&c),both=area(a&b&c&d),some=area(a&c&(b|d)))
            rows.append(r)
            if cut==2:print(band,l,ha,*[round(float(v),3) for v in list(r.values())[-3:]],flush=True)
    store('area.csv',rows)
