from blocks import *
import traceback
def stamp(job):
    i,t=job
    path=Path(f'cut{i:02d}.npz')
    if path.exists():return
    h,n=part(t,0,524287)
    pos=h.index(b'\xd3BLK')
    tail=part(t,n-16384,n-1)[0]
    ind=tail.split(b'#ASDF BLOCK INDEX')[-1]
    offsets=[int(x) for x in re.findall(rb'- (\d+)',ind)]
    assert offsets[0]==pos
    level=t['calib_level']
    key='dq' if level=='2' else 'weight'
    def index(k):
        m=re.search(rb'^  '+k.encode()+rb': !core/ndarray-.*?\n    source: (\d+)',h[:pos],re.M)
        if not m:raise ValueError([x[:50] for x in h[:pos].splitlines() if x.startswith(b'  ') and not x.startswith(b'   ')][-24:])
        return int(m[1])
    a,b=index('data'),index(key)
    lo=offsets[a];hi=offsets[b+1]-1
    assert 0<hi-lo<230000000
    chunk=part(t,lo,hi)[0]
    assert len(chunk)==hi-lo+1
    buf=io.BytesIO()
    buf.write(h);buf.seek(lo);buf.write(chunk);buf.seek(n-len(tail));buf.write(tail);buf.seek(0)
    out=dict(sha=hashlib.sha256(chunk).hexdigest(),lo=lo,hi=hi,uri=t['dataURL'],hsha=hashlib.sha256(h[:pos]).hexdigest())
    with asdf.open(buf,ignore_unrecognized_tag=True,ignore_missing_extensions=True) as f:
        root=f.tree['roman']
        w=root['meta']['wcs']
        data=np.asarray(root['data']);mask=np.asarray(root[key])
        print(i,key,a,b,data.shape,flush=True)
        for j in (a,b):
            start=offsets[j]-lo
            size=int.from_bytes(chunk[start+22:start+30],"big")
            assert hashlib.md5(memoryview(chunk)[start+54:start+54+size]).digest()==chunk[start+38:start+54]
        coords={r['target']:(float(r['ra']),float(r['dec'])) for r in read('coverage.csv')}
        for j,k in enumerate(t['targets'].split('|')):
            ra,dec=coords[k];x,y=map(float,w.invert(ra,dec))
            assert separation(ra,dec,*w(x,y))*3600<.01
            X,Y=round(x),round(y);r=26
            sl=np.s_[Y-r:Y+r+1,X-r:X+r+1]
            z=data[sl].copy();q=mask[sl]
            if key=='dq':z[(q&3)!=0]=np.nan
            else:z[~(q>0)]=np.nan
            assert z.shape==(53,53)
            u,v=w([x+1,x],[y,y+1])
            mat=np.array([(u-ra)*np.cos(np.radians(dec)),v-dec])*3600
            out.update({f'z{j}':z,f'xy{j}':[x,y],f'mat{j}':mat})
    np.savez_compressed(path,**out)
def run(job):
    for _ in range(1):
        try:return stamp(job)
        except Exception as e:traceback.print_exc();print(job[0],type(e).__name__,str(e)[:390],flush=True)
    print('failed',job[0],flush=True)
if __name__=='__main__':
    jobs=[(i,x) for i,x in enumerate(read('images.csv')) if x['calib_level']=='2' or 'REBELS' in x['targets']]
    if len(sys.argv)>1:jobs=[jobs[0],jobs[-1]]
    with ThreadPoolExecutor(3) as pool:list(pool.map(run,jobs))
