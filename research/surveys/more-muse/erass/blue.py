"""Supplementary blue-line predictions using the same chronological split."""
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
    a[:,mask]=0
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
             sep=round(step*dist,3),survey=cat[n]['product'],neighbor=cat[n]['label'],score=round(score,3),
             first=names[order[0]],second=names[order[1]],early=fmt(v)))
    if found:save('blue.csv',found)
    else:Path('blue.csv').write_text('id,sign,x,y,z,ra,dec,sep,survey,neighbor,score,first,second,early\n')
    k,i,j=np.unravel_index(np.argmax(d),d.shape)
    ra,dec=w.all_pix2world(j,i,0)
    dist,n=tree.query([j,i])
    print(k,i,j,ra,dec,dist*step,cat[n],d[k-10:k+11,i,j])
