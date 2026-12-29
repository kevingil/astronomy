"""Simultaneous native-pixel extraction for the north and south peaks."""
from native import *
from collections import defaultdict

peaks=['3','0']
positions={r['id']:r for r in table('joint.csv') if r['stage']=='joint'}
widths={(r['axis'],r['id']):np.sqrt(np.array([float(r[k]) for k in ['sigma_wave','sigma_cross']])**2-1/6) for r in table('centers.csv') if r['stage']=='joint'}
wave=float(positions['3']['wave'])
targets={key:wave*f for key,f in lines.items()}
controls=[v/1000 for v in range(3892,4087,3) if min(abs(v/1000-l) for l in targets.values())>=.017]

def extract(d,centers,width):
    lo=np.floor(centers.min(axis=0)).astype(int)-8
    hi=np.ceil(centers.max(axis=0)).astype(int)+8
    assert min(lo)>=0 and np.all(hi<d.shape[::-1])
    yy,xx=np.mgrid[lo[1]:hi[1]+1,lo[0]:hi[0]+1]
    ok=np.isfinite(d[yy,xx])
    x,y=xx[ok],yy[ok]
    b=d[y,x]
    templates=[]
    for (cx,cy),(sx,sy) in zip(centers,width):
        w=np.exp(-.5*(((x-cx)/sx)**2+((y-cy)/sy)**2))/(2*np.pi*sx*sy)
        templates.append(w)
    common=np.column_stack([*templates,(x-np.mean(x))/10])
    for kind in ['plane','rows']:
        cols=np.column_stack([np.ones(len(x)),(y-np.mean(y))/10]) if kind=='plane' else np.eye(hi[1]-lo[1]+1)[y-lo[1]]
        A=np.column_stack([common,cols])
        weight=np.ones(len(b))
        for step in range(4):
            coeff=np.linalg.lstsq(A*weight[:,None],b*weight,rcond=None)[0]
            diff=abs(b-A@coeff)
            s=mad(b-A@coeff,scale='normal')
            weight=np.sqrt(np.minimum(1,2.5*s/np.maximum(diff,1.e-12)))
        yield kind,coeff[:2],np.sum(~ok),np.min(np.sum(templates,axis=1))

def run():
    raw=[]
    stacks=defaultdict(list)
    for t in records:
        axis=t['grism'][-1]
        program=t['name'][3:7]
        r=next(m for m in table('strips.csv') if m['name']==t['name'])
        d,dq=data(r)
        d[(d==0)|(dq&7!=0)]=np.nan
        if axis=='C':d=d.T
        pixel=[wcs(t).all_world2pix(float(positions[k]['ra']),float(positions[k]['dec']),0) for k in peaks]
        width=[widths[axis,k] for k in peaks]
        values=defaultdict(list)
        for label,l in list(targets.items())+[('control',l) for l in controls]:
            centers=np.array([project(x,y,l*float(positions[k]['wave'])/wave,axis) for (x,y),k in zip(pixel,peaks)])
            centers[:,1]-=int(r['lo'])
            if axis=='C':centers=centers[:,::-1]
            for model,flux,nmask,coverage in extract(d,centers,width):
                raw.append(dict(name=t['name'],program=program,axis=axis,model=model,line=label,wave=l,north=flux[0],south=flux[1],masked=nmask,coverage=coverage))
                values[model].append(flux)
        for model,v in values.items():stacks[program,axis,model].append(v)
    store('deblend-raw.csv',raw)
    results=[]
    for (program,axis,model),values in stacks.items():
        assert len(values)==8
        for stage,arr in [('first',values[:4]),('last',values[4:]),('all',values)]:
            for j,peak in enumerate(['north','south']):
                vals=np.array(arr)[:,:,j]
                v=np.median(vals,axis=0)
                sky=v[len(targets):]
                bg=np.median(sky)
                rms=mad(sky,scale='normal')
                for k,line in enumerate(targets):
                    results.append(dict(program=program,axis=axis,model=model,stage=stage,peak=peak,line=line,signal=v[k]-bg,scatter=rms,contrast=(v[k]-bg)/rms,positive=sum(vals[:,k]>bg),higher=sum(sky>=v[k]),controls=len(sky),relative=(v[k]-bg)/(v[0]-bg)))
    store('deblend.csv',results)
if __name__=='__main__':run()
