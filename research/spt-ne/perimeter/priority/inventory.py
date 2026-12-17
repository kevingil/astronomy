from survey import *
def run(t):
    k,u,q=t
    url=tap(u,'SELECT TOP 2000 table_name,description FROM TAP_SCHEMA.tables '+q)
    m=dict(key=k,url=url,status='',sha='',n='',error='')
    try:
        r=requests.get(url,timeout=55)
        m.update(status=r.status_code,sha=hashlib.sha256(r.content).hexdigest())
        r.raise_for_status()
        print(k,r.text[:210])
        assert r.text.startswith(('table_name,','"table_name"')),r.text[-145:]
        names=[i for i in csv.DictReader(io.StringIO(r.text)) if not i['table_name'].lower().startswith('mydb.') and any(key in str(i).lower() for key in ['redshift','muse','specz'])]
        m['n']=len(names)
        print(k,len(names),[i.get('table_name') for i in names][:25])
        if names:save(k+'-inventory.csv',[dict(url=url,sha=m['sha'],table_name=i['table_name'],description=i['description']) for i in names])
    except Exception as e:m['error']=str(e)[:155]
    return m
if __name__=='__main__':
    with ThreadPoolExecutor(2) as pool:save('inventory.csv',list(pool.map(run,[('eso','https://archive.eso.org/tap_cat/sync',''),('noir','https://datalab.noirlab.edu/tap/sync',"WHERE table_name LIKE '%specz%' OR table_name LIKE '%redshift%'")])))
