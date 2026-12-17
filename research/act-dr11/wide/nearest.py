from frame import *
def xy(a,d):
    return np.stack([(ra-np.asarray(a,float))*3600*np.cos(np.deg2rad(dec)),(np.asarray(d,float)-dec)*3600],axis=-1)
def coor(t):return xy(*[[v[k] for v in t] for k in ('ra','dec')])
def compare():
    trials=read('early.csv')
    p=coor(trials)
    rows=[dict(id=t['id'],k=t['k'],sign=t['sign']) for t in trials]
    for k in ['peaks','q1','deep','dr11','original']:
        if k=='dr11':
            f=fits.getdata(cache/'act-dr11.fits')
            a=f[f['brick_primary']]
            loc=xy(a['ra'],a['dec'])
            ids=a['objid']
        else:
            f=read(k+'.csv') if k!='original' else [t for t in read('../../ab/muse/act-tests.csv') if t['sign']=='1' and t['repeat']=='1']
            loc=coor(f)
            ids=[t['i' if k=='peaks' else 'id' if k=='original' else 'object_id'] for t in f]
        d,j=cKDTree(loc).query(p)
        for r,sep,i in zip(rows,d,j):r.update({k:round(sep,3),k+'id':ids[i]})
    return rows
if __name__=='__main__':save('nearest.csv',compare())
