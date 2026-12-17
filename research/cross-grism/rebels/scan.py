from geometry import *
from scipy.ndimage import maximum_filter
from scipy.interpolate import RectBivariateSpline
from scipy.spatial import cKDTree
ref=wcs(records[0])
def project(x,y,l,axis):
    a,b=displacement(x,y,l,axis)
    return x+a,y+b
def detector(t,x,y):
    return wcs(t).all_world2pix(*ref.all_pix2world(x,y,0),0)
def stack(group,axis):
    out=[]
    u=np.linspace(0,2047,49)
    yy,xx=np.meshgrid(u,u,indexing='ij')
    x,y=xx,yy
    for _ in range(4):
        a,b=displacement(x,y,4.15,axis)
        x,y=xx-a,yy-b
    for t in select(groups[group]):
        if t['grism'][-1]!=axis:continue
        d=np.load(folder/(t['name']+'.npy'))
        q=next(r for r in table(group+'.csv') if r['name']==t['name'])
        assert hashlib.sha256(d.tobytes()).hexdigest()==q['filtered']
        d=d.astype('f')
        x1,y1=detector(t,x,y)
        a,b=project(x1,y1,4.15,axis)
        def full(z):
            s=np.arange(2048)
            return RectBivariateSpline(u,u,z)(s,s).astype('f')
        out.append(map_coordinates(d,[full(b),full(a)],order=1))
    d=np.sum(out,axis=0)/2
    local=1.4826*np.median(abs(d).reshape(32,64,32,64),axis=(1,3))
    from scipy.ndimage import zoom
    return d/np.maximum(.9,zoom(local,64,order=1))
def allpairs(r,c,sign):
    def peaks(d):
        z=d*sign
        return np.argwhere((z>=4)&(z==maximum_filter(z,5)))[:,::-1]
    hr,hc=peaks(r),peaks(c)
    print(sign,len(hr),len(hc),flush=True)
    if not len(hr) or not len(hc):return []
    # Match projected sums loosely, then invert with the full polynomial models.
    tree=cKDTree(np.sum(hc,axis=1)[:,None])
    ii=[];jj=[]
    for i,indices in enumerate(tree.query_ball_point((np.sum(hr,axis=1)-66)[:,None],45)):
        ii.extend([i]*len(indices));jj.extend(indices)
    if not ii:return []
    rx,ry=hr[ii].T
    cx,cy=hc[jj].T
    x,y=cx+43.,ry+25.
    l=3.937+(rx-x)*.000975
    mask=(l>=3.98)&(l<4.34)
    x,y,l,rx,ry,cx,cy=[v[mask] for v in (x,y,l,rx,ry,cx,cy)]
    for _ in range(5):
        a,b=displacement(x,y,l,'R')
        g,h=displacement(x,y,l,'C')
        x,y=cx-g,ry-b
        l=l+.00049*((rx-a-x)+(cy-h-y))
    err=np.maximum(abs(rx-a-x),abs(cy-h-y))
    keep=(err<=4.5)&(l>=4.04)&(l<=4.28)&(x>=15)&(y>=15)&(x<2032)&(y<2032)
    x,y,l,rx,ry,cx,cy=[v[keep] for v in (x,y,l,rx,ry,cx,cy)]
    # Distribute residual equally between orthogonal detector coordinates.
    x+=.5*(rx-x-a[keep])
    y+=.5*(cy-y-h[keep])
    err=np.max(np.abs(np.array([*project(x,y,l,'R'),*project(x,y,l,'C')])-np.array([rx,ry,cx,cy])),axis=0)
    keep=err<=2.5
    print('geometry',int(keep.sum()),flush=True)
    return [dict(sign=sign,x=x[i],y=y[i],wave=l[i],err=err[i]) for i in np.where(keep)[0]]
def sample(group,trials):
    if not trials:return []
    x,y,l,sgn=[np.array([float(t[k]) for t in trials]) for k in ('x','y','wave','sign')]
    fields={}
    if group.startswith('visit'):
        return follow(group,trials,x,y,l,sgn)
    for axis in 'RC':
        proj=[detector(t,x,y) for t in select(groups[group]) if t['grism'][-1]==axis]
        images=[np.load(folder/(t['name']+'.npy'),mmap_mode='r').astype('f') for t in select(groups[group]) if t['grism'][-1]==axis]
        for label,f in [('strong',1),('weak',4960.295/5008.24),('Hb',4862.68/5008.24)]:
            vals=[]
            for d,(u,v) in zip(images,proj):
                xp,yp=project(u,v,l*f,axis)
                vals.append(map_coordinates(d,[yp,xp],order=1))
            fields[group+'_'+axis+'_'+label]=sgn*np.sum(vals,axis=0)/2
    return [dict(t,**{k:round(float(v[i]),4) for k,v in fields.items()}) for i,t in enumerate(trials)]
def search():
    r,c=[stack('early',axis) for axis in 'RC']
    rows=sample('early',allpairs(r,c,1)+allpairs(r,c,-1))
    passed=[]
    for t in rows:
        a,b=sorted(t['early_'+k+'_weak'] for k in 'RC')
        if a>=1 and b>=2.5 and min(t['early_'+k+'_strong'] for k in 'RC')>=4:
            ra,dec=ref.all_pix2world(t['x'],t['y'],0)
            t=dict(t,ra=float(ra),dec=float(dec),z=t['wave']/.500824-1)
            passed.append(t)
    unique=[]
    for t in sorted(passed,key=lambda q:-sum(q['early_'+k+'_strong'] for k in 'RC')):
        if any(t['sign']==p['sign'] and np.hypot(t['x']-p['x'],t['y']-p['y'])<5 and abs(t['wave']-p['wave'])<.006 for p in unique):continue
        t.update(id=len(unique))
        unique.append(t)
    if rows:store('aligned.csv',rows)
    else:Path('aligned.csv').write_text('sign,x,y,wave,err,early_R_strong,early_R_weak,early_R_Hb,early_C_strong,early_C_weak,early_C_Hb\n')
    if unique:store('trials.csv',unique)
    else:Path('trials.csv').write_text('sign,x,y,wave,err,early_R_strong,early_R_weak,early_R_Hb,early_C_strong,early_C_weak,early_C_Hb,ra,dec,z,id\n')
    print('retained',len(unique))
def digest():
    return ''.join(hashlib.sha256(Path(n).read_bytes()).hexdigest()+'  '+n+'\n' for n in ['protocol.md','prep.py','geometry.py','scan.py','early.csv','trials.csv','../REBELS-25-inputs.csv','../REBELS-25-models.csv','../inputs.py'])
def follow(group,trials,x,y,l,sgn):
    rows=[dict(t) for t in trials]
    for number,key in enumerate(groups['independent']):
        values={}
        for t in select([key]):
            u,v=detector(t,x,y)
            d=np.load(folder/(t['name']+'.npy')).astype('f')
            for label,f in [('strong',1),('weak',4960.295/5008.24),('Hb',4862.68/5008.24)]:
                xp,yp=project(u,v,l*f,'R')
                values[label]=values.get(label,0)+sgn*map_coordinates(d,[yp,xp],order=1)/2
        for i,t in enumerate(rows):
            t.update({'visit'+str(number)+'_'+k:round(float(a[i]),4) for k,a in values.items()})
    eligible=np.ones(len(x),bool)
    for t in records:
        u,v=detector(t,x,y)
        for f in [1,4960.295/5008.24,4862.68/5008.24]:
            xp,yp=project(u,v,l*f,t['grism'][-1])
            eligible&=(xp>36)&(xp<2012)&(yp>36)&(yp<2012)
    for i,t in enumerate(rows):
        a,b=sorted([t['visit0_weak'],t['visit1_weak']])
        t.update(eligible=int(eligible[i]),third=int(eligible[i] and t['repeat']=='1' and a>=1 and b>=2 and min(t['visit0_strong'],t['visit1_strong'])>=3))
    return rows

if __name__=='__main__':
    if sys.argv[1]=='visit':
        assert digest()==Path('freeze.sha256').read_text()
        for t in table('independent.csv'):
            d=np.load(folder/(t['name']+'.npy'))
            assert hashlib.sha256(d.tobytes()).hexdigest()==t['filtered']
        rows=sample('visit',table('results.csv'))
        if rows:store('follow.csv',rows)
        else:Path('follow.csv').write_text(Path('results.csv').read_text().strip()+',eligible,third\n')
        print('third test',sum(t['third'] for t in rows))
        sys.exit()
    if sys.argv[1]=='early':
        assert not Path('freeze.sha256').exists()
        search()
        with open('freeze.sha256','x') as h:h.write(digest())
    else:
        assert digest()==Path('freeze.sha256').read_text()
        for t in table('late.csv'):
            d=np.load(folder/(t['name']+'.npy'))
            assert hashlib.sha256(d.tobytes()).hexdigest()==t['filtered']
        rows=sample('late',table('trials.csv'))
        for t in rows:
            a,b=sorted(t['late_'+k+'_weak'] for k in 'RC')
            t.update(repeat=int(a>=1 and b>=2 and min(t['late_'+k+'_strong'] for k in 'RC')>=3))
        if rows:store('results.csv',rows)
        else:Path('results.csv').write_text(Path('trials.csv').read_text().strip()+',late_R_strong,late_R_weak,late_R_Hb,late_C_strong,late_C_weak,late_C_Hb,repeat\n')
        print('repeated',sum(t['repeat'] for t in rows))
