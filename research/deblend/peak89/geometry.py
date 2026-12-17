"""Infer which slit crosses the detector row of interest using spectral shifts."""
from catalogue import *
def fit():
    sky=read('sky.csv')
    def pick(mask,setting,y):
        name={15:['S20130828S0139','S20130828S0142'],16:['S20131107S0102','S20131107S0107']}[mask][setting]
        return min((r for r in sky if r['name']==name),key=lambda t:abs(int(t['y'])-y))
    pts=[]
    for r in read('mask-GS2012BQ059-15.csv'):
        if r['PRIORITY']=='0':continue
        x,y=rel(float(r['RA'])*15,float(r['DEC']))
        row=2*float(r['Y_CCD'])
        p,q=[pick(15,i,row) for i in [0,1]]
        u,v=int(p['x']),int(q['x'])
        if abs(v-u-115)>2:continue
        pts.append(dict(id=r['ID'],west=x,north=y,row=row,u=u,v=v,shift=v-u))
    A=np.array([[1,r['west'],r['north'],r['north']**2] for r in pts])
    obs=np.array([r['u'] for r in pts])
    beta=np.linalg.lstsq(A,obs,rcond=None)[0]
    for r,res in zip(pts,obs-A@beta):r['residual']=res
    print(len(pts),beta,max(abs(obs-A@beta)))
    save('slit-fit.csv',pts)
    rows=[]
    for i in range(2475,2622,6):
        p,q=[pick(16,k,i) for k in [0,1]]
        u,v=int(p['x']),int(q['x'])
        rows.append(dict(row=i,u=u,v=v,shift=v-u,expected=beta[0],estimated_west=(u-beta[0])/beta[1]))
    save('row-test.csv',rows)
    print(rows[len(rows)//2])
if __name__=='__main__':fit()
