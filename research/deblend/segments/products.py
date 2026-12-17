"""Recover compact label maps of the MUSE search fields and check independent missions."""
from pathlib import Path
import sys,io,requests,hashlib,csv,json
sys.path[:0]=['../../spt-ne','..']
from positions import *
from prior import tap,make
import urllib.parse
segdir=Path('../../spt-ne/perimeter/priority/field')
def cut(key):
    a,b,_,_,_=field(key)
    meta=read(segdir/'seg.csv')[0]
    u=make('https://eas.esac.esa.int/sas-cutout/cutout',TAPCLIENT='ASTROQUERY',FILEPATH=meta['file_path']+'/'+meta['file_name'],POS=f'CIRCLE,{a},{b},0.012')
    r=requests.get(u,timeout=80)
    r.raise_for_status()
    d,h=fits.getdata(io.BytesIO(r.content),header=True)
    print(key,d.shape,np.unique(d).size,flush=True)
    assert d.ndim==2 and min(d.shape)>=820 and WCS(h).has_celestial
    np.savez_compressed(key+'-map.npz',labels=d,header=h.tostring())
    return dict(field=key,url=u,sha=hashlib.sha256(r.content).hexdigest(),labels=hashlib.sha256(d.tobytes()).hexdigest(),size=len(r.content))
def jobs():
    for key in ['NE','SW']:
        a,b,_,_,_=field(key)
        area=f"1=CONTAINS(POINT('ICRS',right_ascension,declination),CIRCLE('ICRS',{a},{b},0.019))"
        yield key+'-mer',tap('https://eas.esac.esa.int/tap-server/tap/sync',f'SELECT TOP 2000 object_id,right_ascension as ra,declination as dec,segmentation_map_id,segmentation_area,parent_id,deblended_flag,det_quality_flag FROM dr1.mer_catalogue_deep_survey WHERE {area}')
    for n in ['e6a8-s992','jn6q-1t35']:
        yield 'doi-'+n,'https://api.datacite.org/dois/10.17909/'+n
    pos="1=CONTAINS(POINT('ICRS',62.80317584,-48.31678627),s_region)"
    for name,url in [('mast','https://mast.stsci.edu/vo-tap/api/v0.1/tap/sync'),('roman','https://roman.stsci.edu/vo-tap/api/v0.1/tap/sync')]:
        yield name,tap(url,f"SELECT TOP 100 obs_id,obs_collection,instrument_name FROM ivoa.obscore WHERE {pos}")
    for name,query in [('roman-edf','(fulltext "EDF-S" OR fulltext "Euclid Deep Field South") AND (title "Roman" OR fulltext "1062")'),('red-dots','title "Roman" AND (title "commissioning" OR title "red dots")')]:
        yield name,make('https://inspirehep.net/api/literature',q=query,fields='titles,arxiv_eprints,dois',size=100)
def visit(t):
    k,u=t
    meta=dict(key=k,url=u,status='',sha='',n='',error='')
    try:
        r=requests.get(u,timeout=45)
        meta.update(status=r.status_code,sha=hashlib.sha256(r.content).hexdigest())
        r.raise_for_status()
        if k.startswith('doi-'):
            d=r.json()['data']['attributes']
            rows=[dict(title=d['titles'][0]['title'],url=d['url'],detail=d['descriptions'][0]['description'])]
        elif 'inspirehep' in u:
            rows=[dict(id=s['id'],title=s['metadata']['titles'][0]['title'],arxiv=next((n['value'] for n in s['metadata'].get('arxiv_eprints',[])),''))for s in r.json()['hits']['hits']]
        else:
            assert not r.text.strip().startswith('<'),r.text[-120:]
            rows=list(csv.DictReader(io.StringIO(r.text)))
        meta['n']=len(rows)
        if rows:save(k+'.csv',rows)
    except Exception as e:meta['error']=str(e)[:110]
    print(k,meta['status'],meta['n'],meta['error'][:55],flush=True)
    return meta
if __name__=='__main__':
    with ThreadPoolExecutor(3) as pool:
        save('maps.csv',list(pool.map(cut,['NE','SW'])))
        save('queries.csv',list(pool.map(visit,jobs())))
