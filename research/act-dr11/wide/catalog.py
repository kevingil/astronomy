from frame import *
def getlist(t):
    key,sql=t
    path=url('https://eas.esac.esa.int/tap-server/tap/sync',REQUEST='doQuery',LANG='ADQL',FORMAT='csv',QUERY=sql)
    m=dict(key=key,url=path,status='',sha='',n='',error='')
    try:
        r=requests.get(path,timeout=60)
        m.update(status=r.status_code,sha=hashlib.sha256(r.content).hexdigest())
        r.raise_for_status()
        rows=list(csv.DictReader(io.StringIO(r.text)))
        if rows:save(key+'.csv',rows)
        m.update(n=len(rows))
    except Exception as e:m['error']=str(e)[:120]
    print(key,m['n'],m['error'],flush=True)
    return m
if __name__=='__main__':
    jobs=[('visits',"SELECT TOP 100 file_name,file_path,observation_id_list,mosaic_product_oid,zero_point,processing_mode,filter_name,tile_index FROM dr1.mosaic_product WHERE instrument_name='VIS' AND tile_index IN (101292159,102023479)")]
    for key,table in [('q1','q1.mer_catalogue'),('deep','dr1.mer_catalogue_deep_survey')]:
        jobs.append((key,f"SELECT TOP 3000 object_id,right_ascension as ra,declination as dec FROM {table} WHERE 1=CONTAINS(POINT('ICRS',right_ascension,declination),CIRCLE('ICRS',{ra},{dec},0.016))"))
    with ThreadPoolExecutor(2) as pool:save('query.csv',list(pool.map(getlist,jobs)))
