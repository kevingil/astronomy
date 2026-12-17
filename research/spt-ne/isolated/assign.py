from single import *
from astropy.io import fits
from collections import Counter
epochs=Path('../perimeter/priority/field/epochs')
def pos(a,b):
    return np.array([(center[0]-np.asarray(a,float))*3600*np.cos(np.radians(center[1])),(np.asarray(b,float)-center[1])*3600]).T
def xy(t,a='ra',b='dec'):
    return pos([r[a] for r in t],[r[b] for r in t])
trans={'O2':3727.42,'Ne3':3868.76,'Ne3b':3967.5,'Hd':4101.74,'Hg':4340.47,'O3a':4363.21,'He2':4685.68,'Hb':4861.33,'O3b':4958.91,'O3':5006.84,'He1':5875.62,'O1':6300.3,'N2b':6548.05,'Ha':6562.8,'N2':6583.45,'S2a':6716.44,'S2b':6730.82,'Ne5':3425.86,'Mg2':2797.8}
def catalogs():
    old=[t for t in read('../../ab/catalog/catalog.csv') if t['field']=='NE']
    mer=read('../../deblend/segments/NE-mer.csv')
    q1=read(epochs/'q1-field.csv')
    dr=fits.getdata(cache/'prior-tractorDR11')
    dr=dr[dr['brick_primary']]
    r=read('../../deblend/segments/NE-positions.csv')
    return {k:cKDTree(q) for k,q in [('old',xy(old)),('mer',xy(mer)),('q1',xy(q1,'ALPHA_J2000','DELTA_J2000')),('dr11',pos(dr['ra'],dr['dec'])),('peak',xy([t for t in r if t['tag']=='peak']))]}
def earlier():
    r=[]
    for source,key in [('../validation.csv','repeated'),('../perimeter/results.csv','repeat'),('../../deblend/segments/NE-results.csv','repeat')]:
        for t in read(source):
            if t['sign']=='1' and t[key]=='1':
                r.append(t)
    return r
def classify():
    tree=catalogs()
    prev=earlier()
    xx=xy(prev)
    z=np.array([float(t['z']) for t in prev])
    w=(1+z[:,None])*np.array(list(trans.values()))
    rows=[]
    for t in read('results.csv'):
        if t['repeat']!='1' or t['sign']!='1':continue
        p=pos(t['ra'],t['dec'])
        d=np.linalg.norm(xx-p,axis=1)
        dl=abs(w-float(t['lam']))
        i,j=np.unravel_index(np.argmin((d[:,None]/1.4)**2+(dl/4)**2),dl.shape)
        dist={k:round(tr.query(p)[0],3) for k,tr in tree.items()}
        rows.append(dict(id=t['id'],ra=t['ra'],dec=t['dec'],lam=t['lam'],a=t['score'],b=t['last'],k=t['k'],**dist,near=min(dist[c] for c in ['old','mer','q1','dr11']),z=z[i],line=list(trans)[j],d=round(d[i],3),dl=round(dl[i,j],3),assoc=int(d[i]<2.3 and dl[i,j]<5.5)))
    save('review.csv',rows)
    print(Counter((t['sign'],t['repeat']) for t in read('results.csv')))
    print(Counter((r['assoc'],r['near']>1) for r in rows))
    for t in sorted(rows,key=lambda t:-min(float(t['a']),float(t['b']))):
        if t['near']>.85 or not t['assoc'] and t['near']>.5:
            print(*(t[k] for k in ['id','lam','a','b','k','near','peak','z','line','d','dl']))
if __name__=='__main__':classify()
