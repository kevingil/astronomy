from extras import *
from pathlib import Path
def tasks():
    yield 'eso-zlists',tap('https://archive.eso.org/tap_cat/sync',"SELECT TOP 500 table_name,description FROM TAP_SCHEMA.tables WHERE LOWER(description) LIKE '%redshift%' OR LOWER(description) LIKE '%muse%'")
    yield 'noir-zlists',tap('https://datalab.noirlab.edu/tap/sync',"SELECT TOP 500 table_name,description FROM TAP_SCHEMA.tables WHERE LOWER(description) LIKE '%redshift%' OR lower(table_name) LIKE '%specz%'")
    yield 'irsa-zlists',tap('https://irsa.ipac.caltech.edu/TAP/sync',"SELECT TOP 500 table_name,description FROM TAP_SCHEMA.tables WHERE LOWER(description) LIKE '%redshift%'")
def viz(task):
    k,host,src=task
    params={'-c':f'{ra:.6f} {dec:.6f}','-c.rs':4,'-out.max':80,'-out.add':'_r,_RAJ,_DEJ','-sort':'_r'}
    if src:params['-source']=src
    url=make(f'https://{host}/viz-bin/asu-tsv',**params)
    m=dict(source=k,url=url,status='',sha='',bytes='',info='',error='')
    try:
        r=requests.get(url,timeout=50)
        m.update(status=r.status_code,sha=hashlib.sha256(r.content).hexdigest(),bytes=len(r.content),info=' '.join(r.text.split())[:100])
        r.raise_for_status()
        assert '#RESOURCE' in r.text and 'QUERY_STATUS=ERROR' not in r.text
        if len(r.content)<450000:Path(k+'.tsv').write_bytes(r.content)
    except Exception as e:m['error']=str(e)[:100] or 'check response'
    print(k,m['status'],m['bytes'],m['info'][:60],flush=True)
    return m
if __name__=='__main__':
    with ThreadPoolExecutor(3) as pool:
        save('lookup.csv',list(pool.map(fetch,tasks())))
        save('allviz.csv',list(pool.map(viz,[('allsky','vizier.cfa.harvard.edu',''),('cdssky','vizier.cds.unistra.fr',''),('vhs','vizier.cfa.harvard.edu','II/367/vhs_dr5'),('des','vizier.cfa.harvard.edu','II/371/des_dr2')])))
