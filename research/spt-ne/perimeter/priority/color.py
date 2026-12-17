"""Compare displacement of the g and i maxima to nearby light peaks in 2017."""
from register import *
def extract(t,ref):
    name=t['name']+'_reducedStack.fits'
    f=np.load(cache/('242-'+name+'.npz'))
    d=f['d']
    assert hashlib.sha256(d.tobytes()).hexdigest()==next(r['cut'] for r in read('gmos.csv') if r['name']==name)
    w=WCS(fits.Header.fromstring(f['h'].item()))
    y,x=np.mgrid[-25:26,-25:26]*.04
    out=[]
    for a,b in ref:
        u,v=w.all_world2pix(ra-(x+a-float(t['west']))/(3600*math.cos(math.radians(dec))),dec+(y+b-float(t['north']))/3600,0)
        tile=map_coordinates(np.nan_to_num(d),[v,u],order=3)
        i,j=np.unravel_index(tile.argmax(),tile.shape)
        out.append([a+x[i,j],b+y[i,j],int(0<i<50 and 0<j<50)])
    return np.array(out)
def run():
    g,i=[next(t for t in read('centers.csv') if t['name'].startswith(date)) for date in ['S20171217','S20171020']]
    ref=reference()
    ok=(np.linalg.norm(ref,axis=1)>4)&(np.linalg.norm(ref,axis=1)<34)
    ok&=cKDTree(ref).query(ref,k=2)[0][:,1]>2
    for t in [g,i]:
        coords=np.array([offset(r['ra'],r['dec']) for r in read(t['name']+'-cat.csv')])
        ok&=cKDTree(coords+[float(t['west']),float(t['north'])]).query(ref)[0]<.37
    ref=np.vstack([bpos*.5,ref[ok]])
    x,y=extract(g,ref),extract(i,ref)
    out=[]
    for j,(r,p,q) in enumerate(zip(ref,x,y)):
        out.append(dict(id=j,west=r[0],north=r[1],gw=p[0],gn=p[1],iw=q[0],inn=q[1],ok=int(p[2]*q[2]),delta=np.linalg.norm(p[:2]-q[:2]),parallel=(p[:2]-q[:2])@(-bpos/np.linalg.norm(bpos))))
    save('color.csv',out)
    controls=[t['delta'] for t in out[1:] if t['ok']]
    print(out[0],len(ref)-1,len(controls),np.percentile(controls,[0,50,90,100]))
if __name__=='__main__':run()
