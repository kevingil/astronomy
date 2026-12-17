import finalize as f
import re
active=list(csvrow for csvrow in f.csv.DictReader(open('../../cases.csv')) if csvrow['status'] in ['Reopen','Hold','Watch','Gas only'])
pts={}
for row in active:
    positions=re.findall(r'(\d+\.\d+)\s+([-+]?\d+\.\d+)',row['position'])
    for i,(a,b) in enumerate(positions):
        a,b=float(a),float(b)
        if any(f.SkyCoord(a,b,unit='deg').separation(f.SkyCoord(x,y,unit='deg')).arcsec<.35 for x,y,_,_ in f.targets.values()):continue
        name=row['id']+(' '+str(i+1) if len(positions)>1 else '')
        z=row['z']
        pts[name]=(a,b,float(z.rstrip('?')) if z else None,'conditional' if '?' in z else 'reported redshift' if z else 'unknown')
def jobs():
    for i,(name,(a,b,_,_)) in enumerate(pts.items()):
        for _,_,_,_,cat,u in list(f.jobs())[:2]:
            if cat=='SIMBAD':
                u=u.split('?')[0]+'?'+f.urllib.parse.urlencode(dict(request='doQuery',lang='adql',format='csv',query=f"SELECT TOP 500 main_id,ra,dec,rvz_redshift,rvz_bibcode FROM basic WHERE 1=CONTAINS(POINT('ICRS',ra,dec),CIRCLE('ICRS',{a},{b},0.003))"))
            else:
                u=u.split('?')[0]+'?'+f.urllib.parse.urlencode(dict(search_type='Near Position Search',in_csys='Equatorial',in_equinox='J2000.0',lon=str(a)+'d',lat=str(b)+'d',radius=.18,of='xml_main'))
            yield str(i),a,b,10.8,cat,u
if __name__=='__main__':
    f.targets=pts
    f.save('additional-distances.csv',f.distances())
    with f.ThreadPoolExecutor(3) as pool:
        p=list(pool.map(f.pull,jobs()))
    f.save('additional-log.csv',[m for m,r in p])
    f.save('additional-matches.csv',[t for m,r in p for t in r if t['target']==list(pts)[int(t['field'])]])
