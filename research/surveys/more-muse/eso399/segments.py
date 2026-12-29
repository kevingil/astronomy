from testcore import *
from align import h
from astropy.table import Table
def catalog():
    d=Table.read(next(dest.glob('*segment*')))
    x,y=rel(d['RA'],d['DEC'])
    rows=[]
    for key,a,b,*_ in targets:
        ra,dec=sky(cx+a,cy+b)
        u,v=h.all_world2pix(ra,dec,0)
        r=np.hypot(x-cx-a,y-cy-b)
        for i in r.argsort():
            t=d[i]
            match=t['Xmin']<=u<=t['Xmax'] and t['Ymin']<=v<=t['Ymax']
            if not match and r[i]>1:continue
            rows.append(dict(key=key,ra=ra,dec=dec,x=u,y=v,id=t['ID'],sep=float(r[i]),x0=t['Xmin'],x1=t['Xmax'],y0=t['Ymin'],y1=t['Ymax'],bbox=int(match),area=t['Area'],flags=t['Flags']))
    save('segments.csv',rows)
if __name__=='__main__':catalog()
