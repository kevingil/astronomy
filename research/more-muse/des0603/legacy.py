from field2 import *
from tractor import get
t=fits.getdata(dest/'opt2-brickdef')
i=(t.RA1<=a)&(t.RA2>a)&(t.DEC1<=b)&(t.DEC2>b)
brick=t.BRICKNAME[i][0]
meta,rows=get(brick)
save('legacy.csv',[meta])
for r in rows:r.update(dist=np.hypot((a-r['ra'])*3600*c,(b-r['dec'])*3600))
save('legacy-objects.csv',sorted(rows,key=lambda r:r['dist']))
