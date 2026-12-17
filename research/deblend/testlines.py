from project import *
from scipy.ndimage import gaussian_filter1d,uniform_filter1d,maximum_filter1d
from collections import Counter
import warnings
warnings.filterwarnings('ignore','All-NaN')
warnings.filterwarnings('ignore','After omitting NaNs')
wave=np.arange(4800,9300,1.25)
families={'O3':(.02,.855,[5006.84,4958.91,4861.33,3727.42,6562.8,3868.76]),
          'Ha':(.02,.402,[6562.8,6583.45,4861.33,5006.84,6716.44,6730.82,3727.42]),
          'O2':(.30,1.36,[3726.032,3728.815,3868.76,4101.74,4340.47,4861.33,5006.84])}
def early(key):
    meta=read(key+'-early.csv')
    a=[]
    for j in range(2):
        f=np.load(cache/f'joint-{key}-{j}.npy')
        for i,t in enumerate([t for t in meta if int(t['j'])==j]):
            assert hashlib.sha256(f[:,180*i:180*(i+1)].tobytes()).hexdigest()==t['extracted']
        a.append(f)
    return a
def norm(d):
    d=d.copy()
    bad=(wave>5770)&(wave<6000)
    d[:,bad]=np.nan
    n=np.isfinite(d)
    def smooth(sig):
        w=gaussian_filter1d(n.astype('f'),sig,axis=1)
        return gaussian_filter1d(np.nan_to_num(d),sig,axis=1)/np.maximum(.01,w),w
    on,h=smooth(1.05)
    off,g=smooth(12)
    q=on-off
    q[(h<.99)|(g<.84)]=np.nan
    q-=np.nanmedian(q,axis=0)
    s=1.4826*np.nanmedian(abs(q),axis=0)
    c=np.nanmedian(s)
    s[(s>5*c)|(s<.2*c)]=np.nan
    q/=s
    q/=np.maximum(1,1.4826*np.nanmedian(abs(q),axis=1))[:,None]
    return np.nan_to_num(q)
def combine(pair):
    a,b=map(norm,pair)
    d=(a+b)/np.sqrt(2.)
    d/=np.maximum(1,1.4826*np.median(abs(d),axis=0))
    d/=np.maximum(1,1.4826*np.median(abs(d),axis=1))[:,None]
    d[:,0]=0
    return a,b,d
def channels(lines,z):
    v=np.rint((np.array(lines)*(1+np.asarray(z)[...,None])-4800)/1.25).astype(int)
    v[(v<0)|(v>=3600)]=0
    return v
def score(h,name):
    a,b=h[...,0],h[...,1]
    if name=='O3':
        ok=(a>=4)&(b>=1.5)&(a>b)&(a<=6*b)
        pair=(a+b/2.98)/np.hypot(1.,1/2.98)
    elif name=='Ha':
        ok=(a>=4)&(b>=2)&(b<1.6*a)
        pair=(a+.6*b)/np.hypot(1,.6)
    else:
        ok=(a>=2.6)&(b>=2.6)&(a<2.1*b)&(b<2.1*a)
        pair=(a+b)/np.sqrt(2.)
    c=h[...,2:].max(axis=-1)
    rank=np.minimum(pair,7)+np.minimum(c,5)
    return np.where(ok&(c>=2)&(pair>=4.7)&(rank>=8.7),rank,0)
def fmt(v):return ' '.join('%.3f'%a for a in v)
def find(key,raw):
    f,g,d=combine(raw)
    sample_rows=[r for r in centers(key) if r['usable']=='1']
    rows=[]
    for name,(lo,hi,lines) in families.items():
        z=np.arange(round(lo*5000),round(hi*5000)+1)*.0002
        k=channels(lines,z)
        for i,t in enumerate(sample_rows):
            for sign in [1,-1]:
                h=sign*d[i,k]
                s=score(h,name)
                ids=np.where((s>0)&(maximum_filter1d(s,13)==s))[0]
                used=[]
                for q in sorted(ids,key=lambda q:(-s[q],-h[q,0])):
                    if any(abs(q-v)<=7 for v in used):continue
                    if min(f[i,k[q,0]]*sign,g[i,k[q,0]]*sign)<=0:continue
                    used.append(q)
                    p=h[q,2:].argmax()+2
                    rows.append(dict(trial=len(rows),id=t['id'],i=i,ra=t['ra'],dec=t['dec'],dist=min(float(t['sep']),float(t['d11'])),sign=sign,family=name,z=round(z[q],5),support=p,rest=lines[p],score=s[q],values=fmt(h[q])))
    save(key+'-trials.csv',rows)
    print('early',key,Counter((r['family'],r['sign']) for r in rows),flush=True)
def validate(key,raw):
    f,g,d=combine(raw)
    rows=read(key+'-trials.csv')
    for t in rows:
        i,sign,p=[int(t[q]) for q in ['i','sign','support']]
        name=t['family']
        k=channels(families[name][2],float(t['z']))
        h=sign*d[i,k]
        a,b,c=h[0],h[1],h[p]
        blocks=sign*np.stack((f[i,k],g[i,k]))[:,:2]
        ok=(a>=3 and b>=1.5 and c>=1.5 and a+b+c>=7 and blocks.min()>0)
        if name=='O3':ok=ok and a>b and a<=6*b
        if name=='Ha':ok=ok and b<=1.6*a
        if name=='O2':ok=b>=2 and a>=2 and max(a,b)<2.1*min(a,b) and a+b>=6 and c>=1.5 and blocks.min()>0
        t.update(later=fmt(h),blocks=fmt(blocks.ravel()),repeat=int(ok))
    save(key+'-results.csv',rows)
    print('later',key,Counter((t['family'],t['sign'],float(t['dist'])>.65) for t in rows if t['repeat']==1),flush=True)
def lock():
    files=['protocol.md','positions.py','project.py','testlines.py','../ab/catalog/catalog.csv','../ab/muse/core-offsets.csv','../ab/muse/ne-offsets.csv']
    files+=[key+'-'+kind+'.csv' for key in fields for kind in ['early','positions','trials']]
    return ''.join(hashlib.sha256(Path(p).read_bytes()).hexdigest()+'  '+p+'\n' for p in files)
if __name__=='__main__':
    for key in fields:find(key,early(key))
    if not Path('freeze.sha256').exists():Path('freeze.sha256').write_text(lock())
    assert Path('freeze.sha256').read_text()==lock()
    for key in fields:validate(key,process(key,[2,3],'late'))
