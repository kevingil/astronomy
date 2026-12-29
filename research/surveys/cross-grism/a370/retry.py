from known import *
if __name__=='__main__':
    old=table('known-queries.csv')
    done={t['trial'] for t in old if t['status']=='200'}
    extra=[r for r in table('trials.csv') if r['id'] in {t['trial'] for t in old} - done]
    res=[search(t) for t in extra]
    if res:
        store('retry.csv',[r for r,_ in res])
        hits=[v for _,lst in res for v in lst]
        if hits:store('retry-hits.csv',hits)
