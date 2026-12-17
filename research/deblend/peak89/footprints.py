from catalogue import *
from prior import tap
api='https://irsa.ipac.caltech.edu/TAP/sync'
shape="object_id,ra,dec,segmentation_map_id,parent_id,semimajor_axis,ellipticity,position_angle,kron_radius,segmentation_area,deblended_flag,extended_flag,point_like_flag"
def requests_list(rectangle=False):
    close=f"1=CONTAINS(POINT('ICRS',ra,dec),CIRCLE('ICRS',{a},{b},0.0015))"
    for t in ['wide_survey','deep_survey','q1']:
        table='euclid_dr1_mer_catalogue_'+t if t!='q1' else 'euclid_q1_mer_catalogue'
        yield t,tap(api,f'SELECT TOP 100 * FROM {table} WHERE {close}')
    yield 'schema',tap(api,"SELECT column_name,unit,description FROM TAP_SCHEMA.columns WHERE table_name='euclid_dr1_mer_catalogue_wide_survey' AND column_name in ('semimajor_axis','ellipticity','kron_radius','position_angle','parent_id','segmentation_map_id','segmentation_area')")
    yield 'products',tap(api,"SELECT TOP 160 uri,contentlength FROM euclid.artifact_euclid_dr1 WHERE uri LIKE 'ibe/data/euclid/dr1/MER/101284308/%'")
    for suf in ['deep','wide_survey']:
        for typ,tab in [('lines','line_features_spe_line_features'),('gal','z_spe_galaxy_candidates')]:
            table=f'euclid_dr1_spectro_{tab}_{suf}'
            region="ra BETWEEN 62.81265 AND 62.81728 AND dec BETWEEN -48.31483 AND -48.31182" if rectangle else close
            yield typ+suf,tap(api,f"SELECT TOP 100 * FROM {table} WHERE {region}")
def request(t):
    key,url=t
    out=dict(name=key,url=url,status='',sha='',rows='',error='')
    try:
        r=requests.get(url,timeout=80)
        out.update(status=r.status_code,sha=hashlib.sha256(r.content).hexdigest())
        r.raise_for_status()
        assert r.text.startswith(("object_id,","uri,","column_name,","ra,","source_id,","objectid,","euclid","spe_","tile_","source_","id,")),r.text[-145:]
        rows=list(csv.DictReader(io.StringIO(r.text)))
        out['rows']=len(rows)
        if key in ("q1","wide_survey","deep_survey"):rows=[{k:r.get(k,"") for k in shape.split(",")} for r in rows]
        if rows:save('field-'+key+'.csv',rows)
    except Exception as e:out['error']=str(e)[:150]
    print(key,out['status'],out['rows'],out['error'],flush=True)
    return out
if __name__=='__main__':
    with ThreadPoolExecutor(2) as pool: save('footprints.csv',list(pool.map(request,requests_list())))
    with ThreadPoolExecutor(2) as pool:save("rectangles.csv",list(pool.map(request,list(requests_list(True))[5:])))
