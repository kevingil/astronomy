from scan import *
if __name__=='__main__':
    for line in open('freeze.sha256'):
        sha,f=line.strip().split('  ',1)
        assert hashlib.sha256(open(f,'rb').read()).hexdigest()==sha
    trials=table('trials.csv')
    for ha in ['F410M','F460M']:
        rows=[t for t in trials if t['hydrogen']==ha]
        if not rows:continue
        a,b,l,s=[np.array([float(t[k]) for t in rows]) for k in ['ra','dec','wave','sign']]
        for k in 'RC':
            for t,z in zip(rows,sample(a,b,l,ha,k,'Ha')*s):t[k+'_Ha']=float(z)
        for t in rows:
            u,v=sorted(t[k+'_Ha'] for k in 'RC')
            t['repeat']=int(u>=2.5 and v>=4)
            t['z']=float(t['wave'])/.500824-1
    store('results.csv',trials)
    from collections import Counter
    print(Counter((t['sign'],t['repeat']) for t in trials))
