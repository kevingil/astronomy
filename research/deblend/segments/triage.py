from selectpeaks import *
from collections import defaultdict
def triage(key):
    tab=read(key+'-positions.csv')
    cat=[r for r in read('../../ab/catalog/catalog.csv') if r['field']==key]
    a,b,*_=field(key)
    def tree_of(rows):
        return cKDTree(np.array([[(a-float(r['ra']))*3600*np.cos(np.radians(b)),(float(r['dec'])-b)*3600] for r in rows]))
    prior=tree_of(cat)
    ids=[r for r in read('../'+key+'-positions.csv') if r['usable']=='1']
    checked=tree_of(ids)
    out=[]
    for r in read(key+'-results.csv'):
        t=tab[int(r['id'])]
        if t['other']!='1' or r['repeat']!='1' or r['sign']!='1':continue
        p=[float(t['x']),float(t['y'])]
        d,i=prior.query(p)
        s,h=checked.query(p)
        out.append(dict(key=key,trial=r['trial'],id=r['id'],tag=t['tag'],family=r['family'],z=r['z'],ra=r['ra'],dec=r['dec'],x=t['x'],y=t['y'],strength=t['strength'],mer=t['sep'],dr11=t['d11'],prior=d,survey=cat[i]['survey'],label=cat[i]['id'],past_id=ids[h]['id'],past_dist=s))
    return out
if __name__=='__main__':
    rows=triage('NE')+triage('SW')
    save('triage.csv',rows)
    for key in ['NE','SW']:
        seen=set()
        for t in rows:
            i=t['id']
            if t['key']!=key or i in seen:continue
            seen.add(i)
            d=min(t['prior'],float(t['dr11']),float(t['mer']))
            if t['past_dist']>.22 or d>.45:
                print(key,i,t['tag'][:1],t['z'],'%.2f %.2f %.2f'%(d,t['past_dist'],float(t['strength'])),t['survey'],t['label'])
        print(len(seen))
