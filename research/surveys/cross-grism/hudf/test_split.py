from split import *
if __name__=='__main__':
    for line in open('split.sha256'):
        sha,f=line.strip().split('  ',1)
        assert hashlib.sha256(open(f,'rb').read()).hexdigest()==sha
    rows=table('split-trials.csv')
    a,b,l,s=[np.array([float(r[k]) for r in rows]) for k in ['ra','dec','wave','sign']]
    for k in 'RC':
        for line in lines:
            for r,z in zip(rows,measure(a,b,l,k,0,line)*s):r['test_'+k+'_'+line]=z
    for r in rows:
        w,v=sorted(r['test_'+k+'_weak'] for k in 'RC')
        r['repeat']=int(w>=1 and v>=1.8 and min(r['test_'+k+'_strong'] for k in 'RC')>=3)
        r['z']=float(r['wave'])/.500824-1
    store('split-results.csv',rows)
