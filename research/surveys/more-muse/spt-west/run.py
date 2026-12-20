"""Share the three LRD-2 screens with a combined prediction manifest."""
from gather import *
sys.path.insert(0,'../lrd2')
import screen,blue,uv
def freeze():
    files=['protocol.md','run.py','align.py','stream.py','staging.py','imaging.csv','tractor.csv','tractor.py','imaging.py','../../blue/protocol.md','prepare.py','gather.py','muse.csv','catalog.csv','discover.csv','early-offsets.csv','trials.csv','blue.csv','uv.csv','../../gs347/cubes.py','../../gs347/inventory.py','../../spt-ne/search.py','../../spt-ne/grid.py','../../blue/scan.py','../../oxygen/doublet.py']
    files+=['../lrd2/'+name for name in ['protocol.md','uv.md','camera.py','screen.py','stream.py','align.py','tiles.py','blue.py','uv.py']]
    return ''.join(hashlib.sha256(Path(name).read_bytes()).hexdigest()+'  '+name+'\n' for name in files)
def validate():
    assert Path('freeze.sha256').read_text()==freeze()
    screen.run('late')
    d=blue.stack(late,'validate.csv')
    rows=read('blue.csv')
    for q in rows:
        ix=blue.channels(float(q['z']))
        v=int(q['sign'])*d[ix.clip(0,len(d)-1),int(q['y']),int(q['x'])]
        v[ix>=len(d)]=0
        p,r=[blue.names.index(q[k]) for k in ('first','second')]
        ok=min(v[:2])>0 and sum(v[:2])>=3*np.sqrt(2) and min(v[p],v[r])>=2
        q.update(late=blue.fmt(v),repeat=int(ok))
    if rows:save('blue-results.csv',rows)
    else:Path('blue-results.csv').write_text(Path('blue.csv').read_text().strip()+',late,repeat\n')
    raw=[screen.make(j,read('validate.csv')) for j in late]
    rows=read('uv.csv')
    for q in rows:
        i,j,k,p,r,s=[int(q[n]) for n in ['i','j','k','p','r','sign']]
        a,b,c=s*d[[k,p,r],i,j]
        v=[s*t[k,i,j] for t in raw]
        q.update(late_alpha=a,late1=b,late2=c,repeat=int(a>=4 and min(v)>0 and min(b,c)>=1.5 and max(b,c)>=2.5))
    if rows:save('uv-results.csv',rows)
    else:Path('uv-results.csv').write_text(Path('uv.csv').read_text().strip()+',late_alpha,late1,late2,repeat\n')
if __name__=='__main__':
    if sys.argv[1]=='early':
        assert not Path('freeze.sha256').exists()
        screen.run('early')
        blue.earlyscan()
        uv.find()
        with open('freeze.sha256','x') as f:f.write(freeze())
    else:validate()
