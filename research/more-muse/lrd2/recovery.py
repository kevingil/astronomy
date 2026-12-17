"""Measure an ALT entry at its published position and redshift, after the search."""
from blue import *
from scipy.ndimage import map_coordinates
if __name__=='__main__':
    q=next(t for t in read('alt.csv') if t['id']=='67347')
    u,v=w.all_world2pix(float(q['ra']),float(q['dec']),0)
    z=float(q['z'])
    rows=[]
    for stage,group,path in [('discovery',early,'discover.csv'),('reserved',late,'validate.csv')]:
        d=stack(group,path)
        for label,p in zip(search.names,search.indices(z)):
            if p>=len(d):continue
            trace=d[p-8:p+9]
            g=map_coordinates(trace,[np.arange(len(trace)),np.full(len(trace),v),np.full(len(trace),u)],order=1)
            i=np.argmax(g)
            rows.append(dict(stage=stage,line=label,expected_air=4800+p*1.25,fixed=g[8],best_in_10A=g[i],offset=(i-8)*1.25))
    save('recovery.csv',rows)
