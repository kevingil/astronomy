from lookup import *
def jobs():
    for i,source in enumerate(['II/371','II/367','J/ApJS/227/3','II/319','VII/259','VII/250','II/379']):
        args={'-source':source,'-c':'62.803176 -48.316786','-c.rs':10,'-out.max':99,'-out.add':'_r,_RAJ,_DEJ','-sort':'_r'}
        yield 'cone'+str(i),make('https://vizier.cfa.harvard.edu/viz-bin/asu-tsv',**args)
def pull(t):
    k,url=t
    m=dict(key=k,url=url,status='',sha='',n='',title='',error='')
    try:
        r=requests.get(url,timeout=32)
        m.update(status=r.status_code,sha=hashlib.sha256(r.content).hexdigest())
        r.raise_for_status()
        lines=r.text.splitlines()
        m['title']=next(s[8:] for s in lines if s.startswith('#Title:'))
        assert 'QUERY_STATUS=ERROR' not in r.text
        rows=[]
        for s in lines:
            try:sep,x,y=map(float,s.split('\t')[:3])
            except ValueError:continue
            rows.append((sep,x,y))
        m['n']=len(rows)
        if rows:Path(k+'.tsv').write_text('\n'.join(s.rstrip() for s in lines)+'\n')
        print(k,m['title'],sorted(rows)[:3],flush=True)
    except Exception as e:m['error']=str(e)[:120] or 'check response'
    return m
if __name__=='__main__':
    with ThreadPoolExecutor(2) as pool:save('wider.csv',list(pool.map(pull,jobs())))
