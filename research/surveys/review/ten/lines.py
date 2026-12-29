"""Check the existing positions in uncombined ESO products, in air wavelengths."""
from xcheck import *
import warnings
warnings.filterwarnings('ignore',category=RuntimeWarning)

def extract(p,a,b,east,north):
    with fits.open(p) as h:
        s=h['DATA'].data
        w=WCS(h['DATA'].header)
        wave=w.spectral.pixel_to_world_values(np.arange(len(s)))*1e10
        x,y=w.celestial.world_to_pixel_values(a+east/3600/np.cos(np.deg2rad(b)),b+north/3600)
        j,i=np.indices(s.shape[1:])
        r=np.hypot(i-x,j-y)*.2
        target=s[:,r<=.45]
        bg=s[:,(r>=1)&(r<=1.6)]
        fraction=np.isfinite(target).mean(axis=1)
        flux=np.nanmean(target,axis=1)-np.nanmedian(bg,axis=1)
        flux[(fraction<.8)|(np.isfinite(bg).mean(axis=1)<.65)]=np.nan
        return wave,flux,np.isfinite(flux).mean()

def tests(line):
    yield 'anchor',line
    for label,rest,others in [
        ('OII',3727.42,[3868.76,4101.74,4340.47,4861.33,4958.91,5006.84,6562.8]),
        ('OIII',5006.84,[3727.42,4861.33,4958.91,6562.8]),
        ('Hb',4861.33,[3727.42,4958.91,5006.84,6562.8]),
        ('Ha',6562.8,[4861.33,4958.91,5006.84,6583.45,6716.44,6730.82]),
        ('CIII',1908.2,[1549.5,1640.4,1666.15,2326,2798]),
        ('Lya',1215.67,[1240,1549.5,1640.4,1666.15,1908.2])]:
        if rest>line:continue
        for t in others:
            v=t*line/rest
            if 5000<v<9110:yield label+'_'+str(t),v

def contrast(w,f,lam):
    # Shift a fixed-width line filter along the same spectrum to evaluate controls.
    def value(x):
        u=abs(w-x)
        center=f[u<=3.125]; wings=f[(u>=8)&(u<=20)]
        if np.isfinite(center).sum()<4 or np.isfinite(wings).sum()<12:return np.nan
        return np.nanmean(center)-np.nanmedian(wings)
    test=value(lam)
    blank=np.array([value(lam+sign*d) for sign in [-1,1] for d in np.arange(26.25,180,3.75)])
    mid=np.nanmedian(blank)
    mad=1.4826*np.nanmedian(abs(blank-mid))
    return round((test-mid)/mad,3) if mad>0 and np.isfinite(blank).sum()>=50 else np.nan

def analyze(aligned=False):
    offsets={r["obs"]:r for r in read(Path("alignment.csv"))} if aligned else {}
    prefix='registered_' if aligned else ''
    cov=[];rows=[]
    for i,anchor,e,n in [(1,5100.23,0,0),(2,5274,0,0),(5,7382.5,0,0),(6,4863,.296,.166),(6,8226,.044,.030),(9,7421,0,0)]:
        k=keys[i]
        a,b=positions[k]
        group=[]
        for row in sorted(read(TEMP/f'eso{i}'),key=lambda r:r['obs_release_date']):
            oid=row['obs_id']
            if not oid.isdigit() or row['instrument_name']!='MUSE':continue
            p=TEMP/oid
            shift=offsets.get(oid)
            if shift and shift["accept"]!="True":continue
            de,dn=(float(shift["east"]),float(shift["north"])) if shift else (0,0)
            w,f,valid=extract(p,a,b,e+de,n+dn)
            c=contrast(w,f,anchor)
            cov.append(dict(name=k,anchor=anchor,obs=oid,valid=round(valid,3),contrast=c,sha256=hashlib.sha256(p.read_bytes()).hexdigest(),url=(TEMP/(oid+'.url')).read_text()))
            if valid>.8 and np.isfinite(c):group.append((oid,w,f))
        print(k,anchor,[(r['obs'],r['valid'],r['contrast']) for r in cov if r['anchor']==anchor],flush=True)
        if len(group)<2:continue
        w=group[0][1]
        fs=np.array([np.interp(w,grid,y) for _,grid,y in group])
        split=len(fs)//2
        sets=[np.nanmean(t,axis=0) for t in [fs[:split],fs[split:],fs]]
        for tag,v in tests(anchor):
            sig=[contrast(w,s,v) for s in sets]
            passed=bool(sig[0]>2 and sig[1]>2 and sig[2]>5)
            rows.append(dict(name=k,anchor=anchor,model=tag,predicted_A=round(v,2),early=sig[0],late=sig[1],total=sig[2],passed=passed))
        subset=[r for r in rows if r['anchor']==anchor]
        print([(r['model'],r['total'],r['passed']) for r in subset if r['model']=='anchor' or r['total']>3])
    write(prefix+'coverage',cov)
    write(prefix+'line_tests',rows)
if __name__=='__main__':analyze('--aligned' in sys.argv)
