from scan import *
def verify():
    for line in open('freeze.sha256'):
        sha,f=line.strip().split('  ',1)
        assert hashlib.sha256(open(f,'rb').read()).hexdigest()==sha
if __name__=='__main__':
    verify()
    rows=table('trials.csv')
    ra,dec,l,s=[[float(t[k]) for t in rows] for k in ['ra','dec','wave','sign']]
    for i in range(2):
        for line in lines:
            val=sample(np.array(ra),np.array(dec),np.array(l),visits[2+i],line)*s
            for r,v in zip(rows,val):r['late_'+'RC'[i]+'_'+line]=float(v)
    for r in rows:
        a,b=sorted(r['late_'+k+'_weak'] for k in 'RC')
        r['repeat']=int(a>=1 and b>=2 and min(r['late_'+k+'_strong'] for k in 'RC')>=3)
        r['hydrogen']=int(min(r['late_'+k+'_Hb'] for k in 'RC')>=2)
        r['z']=float(r['wave'])/.500824-1
    store('results.csv',rows)
    from collections import Counter
    print(Counter((r['sign'],r['repeat'],r['hydrogen']) for r in rows))
