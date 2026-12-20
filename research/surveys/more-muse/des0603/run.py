from resident import *
sys.path.insert(0,'.')
import screen,blue,uv,carbon
from centers import centroid
def memory(j,rows):
    assert j in data and len([r for r in rows if int(r['j'])==j])==15
    return data[j]
screen.make=blue.make=uv.make=memory
def freeze():
    files=['protocol.md','run.py','resident.py','carbon.py','align.py','geometry.csv','geometry.py','camera.py','prepare.py','gather.py','muse.csv','imaging.csv','hubble.csv','catalog.csv','discover.csv','early-offsets.csv','trials.csv','blue.csv','uv.csv','carbon.csv','../../gs347/inventory.py','../../spt-ne/search.py','../../spt-ne/grid.py','../../blue/scan.py','../../oxygen/doublet.py','../../spt-ne/carbon/protocol.md','../spt-west/protocol.md']
    files+=['screen.py']
    files+=['../lrd2/'+name for name in ['uv.md','blue.py','uv.py']]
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
    tests=read('carbon.csv')
    for q in tests:
        k,y,x,p,s=[int(q[n]) for n in ['k','y','x','channel','sign']]
        j=float(q['other'])
        a,b,c=s*d[k,y,x],s*carbon.interp(d,j,y,x),s*d[p,y,x]
        v=np.array([[s*g[k,y,x],s*carbon.interp(g,j,y,x)] for g in raw])
        q.update(late_a=a,late_b=b,late_c=c,blocks=' '.join('%.4f'%u for u in v.ravel()),repeat=int(min(a,b)>=2 and a+b>=6 and c>=2 and np.min(v)>0))
    if tests:save('carbon-results.csv',tests)
    else:Path('carbon-results.csv').write_text(Path('carbon.csv').read_text().strip()+',late_a,late_b,late_c,blocks,repeat\n')
def discovery():
    screen.run('early')
    blue.earlyscan()
    uv.find()
    rows=carbon.find(blue.stack(early,'discover.csv'))
    if rows:save('carbon.csv',rows)
    else:Path('carbon.csv').write_text('id,sign,k,y,x,ra,dec,z,other,line,channel,a,b,c,score,sep,label\n')
    print('counts',*[len(read(f+'.csv')) for f in ['trials','blue','uv','carbon']],flush=True)
    if Path('freeze.sha256').exists():assert freeze()==Path('freeze.sha256').read_text()
    else:Path('freeze.sha256').write_text(freeze())
def follow():
    rows=[]
    for label,fn in [('optical','tests'),('blue','blue-results'),('uv','uv-results'),('carbon','carbon-results')]:
        for t in read(fn+'.csv'):
            if t['repeat']!='1' or t['sign']!='1':continue
            if label in ('optical','uv'):x,y=int(t['j']),int(t['i'])
            else:x,y=int(t['x']),int(t['y'])
            if label=='optical':
                order=np.argsort([-float(t[k]) for k in screen.search.names])[:3]
                ix=screen.search.indices(float(t['z']))[order]
            elif label=='blue':ix=blue.channels(float(t['z']))[:2]
            elif label=='uv':ix=[int(t[k]) for k in 'kpr']
            else:ix=[int(t['k']),round(float(t['other'])),int(t['channel'])]
            for stage,ids in [('early',early),('late',late)]:
                for k in ix:
                    img=np.nan_to_num(sum(data[j][k] for j in ids)/np.sqrt(len(ids)))
                    r=centroid(img,x,y)
                    if r is None:continue
                    u,v,s,h,bound=r
                    ra,dec=screen.w.all_pix2world(u,v,0)
                    rows.append(dict(search=label,id=t['id'],stage=stage,wave=4800+1.25*k,ra=float(ra),dec=float(dec),sigma=s*.4,height=h,boundary=bound,edge=int(min(x,y,92-x,92-y)<3)))
    if rows:save('centers.csv',rows)
if __name__=='__main__':
    group(early,'early')
    discovery()
    group(late,'late')
    validate()
    follow()
