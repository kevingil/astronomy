"""Secondary test of the blue line combinations after empty conventional discovery."""
from screen import *
sys.path.insert(0,'../../blue')
sys.path.insert(0,'../../oxygen')
from scan import peaks,names,fmt,channels
def stack(group,filename):
    rows=read(filename)
    a=sum(make(j,rows) for j in group)/np.sqrt(np.float32(len(group)))
    a/=np.maximum(1,1.4826*np.nanmedian(abs(a),axis=(1,2)))[:,None,None]
    a/=np.maximum(1,1.4826*np.nanmedian(abs(a[::4]),axis=0))
    a=np.nan_to_num(a)
    a[:,np.hypot(x,y)<15]=0
    return a
def earlyscan():
    d=stack(early,'discover.csv')
    found=[]
    for score,sign,i,j,z,v in peaks(d):
        if any(q['sign']==sign and abs(z-q['z'])<.0015 and np.hypot(j-q['x'],i-q['y'])<3.1 for q in found):continue
        ra,dec=w.all_pix2world(j,i,0)
        order=np.argsort(-v[2:])[:2]+2
        dist,n=tree.query([j,i])
        found.append(dict(id=len(found),sign=sign,x=j,y=i,z=z,ra=round(float(ra),8),dec=round(float(dec),8),
             sep=round(.4*dist,3),survey=cat[n]['product'],neighbor=cat[n]['label'],score=round(score,3),
             first=names[order[0]],second=names[order[1]],early=fmt(v)))
    if found:save('blue.csv',found)
    else:Path('blue.csv').write_text('id,sign,x,y,z,ra,dec,sep,survey,neighbor,score,first,second,early\n')
    k,i,j=np.unravel_index(np.argmax(d),d.shape)
    ra,dec=w.all_pix2world(j,i,0)
    dist,n=tree.query([j,i])
    print(k,i,j,ra,dec,dist*.4,cat[n],d[k-10:k+11,i,j])
def manifest():
    return ''.join(hashlib.sha256(Path(f).read_bytes()).hexdigest()+'  '+f+'\n' for f in
                   ['../../blue/protocol.md','../../blue/scan.py','blue.py','blue.csv','freeze.sha256'])
if __name__=='__main__':
    if sys.argv[1]=='early':
        earlyscan()
        with open('blue.sha256','x') as h:h.write(manifest())
    else:
        assert manifest()==Path('blue.sha256').read_text()
        d=stack(late,'validate.csv')
        rows=read('blue.csv')
        for q in rows:
            ix=channels(float(q['z']))
            v=int(q['sign'])*d[ix.clip(0,len(d)-1),int(q['y']),int(q['x'])]
            v[ix>=len(d)]=0
            p,r=[names.index(q[k]) for k in ['first','second']]
            ok=min(v[:2])>0 and sum(v[:2])>=3*np.sqrt(2) and min(v[p],v[r])>=2
            q.update(late=fmt(v),repeat=int(ok))
        if rows:save('blue-results.csv',rows)
        else:Path('blue-results.csv').write_text(Path('blue.csv').read_text().strip()+',late,repeat\n')
