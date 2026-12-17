from pathlib import Path
import sys,hashlib
sys.path.insert(0,'..')
import run
run.setup()
import grid,search
from retrieve import save,read,np,bands,cache,fits
from scipy.ndimage import maximum_filter
from scipy.spatial import cKDTree
from astropy.constants import c as lightspeed
import warnings
warnings.filterwarnings('ignore','All-NaN')
w=search.reference()
cat,_=search.catalog()
dr=fits.getdata(cache.parent/'spt-ne/prior-tractorDR11')
cat=[dict(label=t['survey']+'-'+t['id'],ra=t['ra'],dec=t['dec']) for t in cat]+[dict(label='DR11-'+str(t['objid']),ra=t['ra'],dec=t['dec']) for t in dr]
tree=cKDTree(w.all_world2pix([[float(t['ra']),float(t['dec'])] for t in cat],0))
def stack(first):
    records=[]
    cubes=[np.empty((3600,141,141),dtype='f') for _ in range(2)]
    for b in bands:
        keep=np.arange(b,b+225,1.25)
        idx=round((b-4800)/1.25)
        for n,cube in enumerate(cubes):
            j=n+first
            v,a,xy=grid.load(j,b)
            ix=np.rint((keep-v[0])/1.25).astype(int)
            assert np.max(abs(v[ix]-keep))<.15 and ix.min()>=18 and ix.max()<len(v)-18
            g=grid.filter_cube(a,xy)[ix]
            g[(keep>=5778)&(keep<=5990)]=np.nan
            cube[idx:idx+180]=g
            records.append(dict(block=j,band=b,science=read(cache/f'{j}-{b}.csv')[0]['science'],grid=hashlib.sha256(g.tobytes()).hexdigest()))
        print(first,b,flush=True)
    d=(cubes[0]+cubes[1])/np.sqrt(np.float32(2))
    d/=np.maximum(1,1.4826*np.nanmedian(abs(d[:,::2,::2]),axis=(1,2)))[:,None,None]
    d/=np.maximum(1,1.4826*np.nanmedian(abs(d[::4]),axis=0))
    save('early.csv' if not first else 'late.csv',records)
    return np.nan_to_num(d),cubes
C=lightspeed.to_value('km/s')
def air(l):
    q=(1.e4/l)**2
    return l/(1+1.e-8*(8342.13+2406030/(130-q)+15997/(38.9-q)))
groups=[[1548.204,1550.781],[1640.42],[1660.81,1666.15],[1906.683,1908.734]]
def find():
    d,_=stack(0)
    out=[]
    for s in [1,-1]:
        a=d*s
        for k,i,j in np.argwhere((a>=5)&(a==maximum_filter(a,(5,5,5)))):
            l=4800+1.25*k
            for dv in [0,150,300,450]:
                z=l/air(1215.67*(1+3.0)) *4/(1+dv/C)-1
                if not 3<=z<=5.3:continue
                z=l/air(1215.67*(1+z))*(1+z)/(1+dv/C)-1
                vals=[]
                for ls in groups:
                    members=[]
                    for line in ls:
                        h=int(round((air(line*(1+z))-4800)/1.25))
                        if 0<=h<len(a):members.append((a[h,i,j],h,line))
                    if members:vals.append(max(members))
                if len(vals)<2:continue
                (u,p,l1),(v,r,l2)=sorted(vals,reverse=True)[:2]
                if u<2 or v<1.5:continue
                ra,dec=w.all_pix2world(j,i,0)
                dist,n=tree.query([j,i])
                out.append(dict(sign=s,i=i,j=j,k=k,ra=float(ra),dec=float(dec),wave=l,z=z,dv=dv,alpha=a[k,i,j],line1=l1,p=p,early1=u,line2=l2,r=r,early2=v,sep=.4*dist,label=cat[n]['label'],score=min(10,a[k,i,j])+u+v))
    rows=[]
    for t in sorted(out,key=lambda r:-r['score']):
        if any(q['sign']==t['sign'] and abs(q['k']-t['k'])<=5 and np.hypot(q['i']-t['i'],q['j']-t['j'])<3.1 for q in rows):continue
        rows.append(dict(id=len(rows),**t))
    if rows:save('uv.csv',rows)
    else:Path('uv.csv').write_text('id,sign,i,j,k,ra,dec,wave,z,dv,alpha,line1,p,early1,line2,r,early2,sep,label,score\n')
    print(len(rows))
def digest():
    return ''.join(hashlib.sha256(Path(f).read_bytes()).hexdigest()+'  '+f+'\n' for f in ['protocol.md','scan.py','../run.py','../../spt-ne/grid.py','../../spt-ne/search.py','../retrieve.py','../../ab/muse/core-offsets.csv','uv.csv','early.csv'])
if __name__=='__main__':
    if not Path('freeze.sha256').exists():
        find()
        with open('freeze.sha256','x') as h:h.write(digest())
    assert digest()==Path('freeze.sha256').read_text()
    rows=read('uv.csv')
    if rows:
        d,cubes=stack(2)
        for q in rows:
            i,j,k,p,r,s=[int(q[n]) for n in ['i','j','k','p','r','sign']]
            a,b,c=s*d[[k,p,r],i,j]
            v=[s*t[k,i,j] for t in cubes]
            q.update(late_alpha=a,late1=b,late2=c,block2=v[0],block3=v[1],radius=np.hypot(i-70,j-70)*.4,
                     repeat=int(a>=4 and min(v)>0 and min(b,c)>=1.5 and max(b,c)>=2.5))
        save('results.csv',rows)
