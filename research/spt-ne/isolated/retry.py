from stacks import *
if __name__=='__main__':
    retry={t['obs'] for t in read('requests.csv') if t['error']}
    scans=[s for i in (0,1,2) for s in read(epochs/f'scans-{i}.csv') if s['obs'] in retry and not s['err']]
    a=[];b=[]
    for s in scans:
        m,q=test(s)
        a.append(m);b+=q
        save('retry.csv',a)
        if b:save('stack-retry.csv',b)
