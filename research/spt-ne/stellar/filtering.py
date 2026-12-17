from extract import *
from scipy.ndimage import gaussian_filter1d
from scipy.stats import median_abs_deviation as mad
from pathlib import Path
wave=np.arange(4800,9300,1.25)
lines=np.array([3933.66,3968.47,4101.74,4304.4,4340.47,4861.33,5175.3,5892.9])
def filtered(j):
    a=np.load(cache/f'abs84-{j}.npy')
    assert hashlib.sha256(a.tobytes()).hexdigest()==read('inputs.csv')[j]['sha']
    for lo,hi in [(4800,4820),(5570,5586),(5770,6000),(6292,6308),(6860,6950),(7160,7340),(7580,7710),(8110,8370),(9250,9300)]:
        a[:,(wave>=lo)&(wave<=hi)]=np.nan
    dif=a-np.roll(a,1,axis=1)
    noise=mad(dif,axis=0,nan_policy='omit',scale='normal')
    a[:,noise>3*np.nanmedian(noise)]=np.nan
    def smooth(n):
        count=gaussian_filter1d(np.isfinite(a).astype(float),n,axis=1)
        return gaussian_filter1d(np.nan_to_num(a),n,axis=1)/np.maximum(.1,count),count
    f,small=smooth(2)
    c,big=smooth(16)
    d=c-f
    d[(small<.8)|(big<.7)|~np.isfinite(a)]=np.nan
    d-=np.nanmedian(d,axis=0)
    d/=np.maximum(mad(d,axis=0,nan_policy='omit',scale='normal'),.65*np.nanmedian(abs(d))*1.4826)
    d/=np.maximum(1,mad(d,axis=1,nan_policy='omit',scale='normal'))[:,None]
    return np.nan_to_num(d)
def channels(z):
    k=np.rint(((1+np.asarray(z)[...,None])*lines-4800)/1.25).astype(int)
    k[(k<0)|(k>=len(wave))]=0
    return k
def pair(j):
    a,b=filtered(j),filtered(j+1)
    d=(a+b)/np.sqrt(2)
    d/=np.maximum(1,mad(d,axis=0,scale='normal'))
    return a,b,d
def fmt(arr):return ' '.join('%.3f'%v for v in arr)
def predict():
    _,_,d=pair(0)
    out=[]
    z=np.arange(1200,5751)*.0002
    k=channels(z)
    for m,t in enumerate(read('positions.csv')):
        for sign in [1,-1]:
            h=sign*d[m,k]
            p=h[:,2:].argmax(axis=1)+2
            s=h[np.arange(len(k)),p]
            ok=(h[:,:2].min(axis=1)>1.5)&(h[:,:2].sum(axis=1)>=5)&(s>1.5)
            score=np.minimum(h[:,:2],5).sum(axis=1)+np.minimum(s,5)
            score[~ok]=0
            i=score.argmax()
            if score[i]>=8:
                out.append(dict(**t,m=m,sign=sign,z=round(z[i],5),support=p[i],lab=lines[p[i]],score=score[i],values=fmt(h[i]),predicted=fmt(lines*(1+z[i]))))
    if out:save('trials.csv',out)
    else:Path('trials.csv').write_text('id,role,ra,dec,m,sign,z,support,lab,score,values,predicted\n')
def freeze():
    return ''.join(hashlib.sha256(Path(p).read_bytes()).hexdigest()+'  '+p+'\n' for p in ['protocol.md','extract.py','filtering.py','inputs.csv','positions.csv','trials.csv','../optical.csv','../grid.py'])
def test():
    assert Path('freeze.sha256').read_text()==freeze()
    a,b,d=pair(2)
    rows=read('trials.csv')
    for t in rows:
        i,s,p=[int(t[k]) for k in ('m','sign','support')]
        k=channels(float(t['z']))
        h=s*d[i,k]
        blocks=[s*u[i,k[:2]].sum() for u in (a,b)]
        ok=h[:2].min()>1 and sum(h[:2])>4 and min(blocks)>0 and h[p]>1.5
        t.update(later=fmt(h),pairs=fmt(blocks),repeat=int(ok))
    if rows:save('results.csv',rows)
    else:Path('results.csv').write_text(Path('trials.csv').read_text().strip()+',later,pairs,repeat\n')
if __name__=='__main__':
    predict()
    if not Path('freeze.sha256').exists():Path('freeze.sha256').write_text(freeze())
    test()
