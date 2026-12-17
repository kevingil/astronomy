from recognition import *
from astropy.io.votable import parse
def tries():
    for rad in [.5,.08]:
        yield 'ned'+str(rad),make('https://ned.ipac.caltech.edu/cgi-bin/objsearch',search_type='Near Position Search',in_csys='Equatorial',in_equinox='J2000.0',lon=str(a)+'d',lat=str(b)+'d',radius=rad,of='xml_main')
    for host in ['tapvizier.cds.unistra.fr','tapvizier.u-strasbg.fr']:
        yield 'schema-'+host,tap('https://'+host+'/TAPVizieR/tap/sync',"SELECT TOP 30 table_name,description FROM TAP_SCHEMA.tables WHERE table_name LIKE '%ApJS/227/3/%'")
    for f in ['ReadMe','table3.dat','table4.dat']:
        yield f,'https://cdsarc.cds.unistra.fr/ftp/J/ApJS/227/3/'+f
    for host in ['vizier.u-strasbg.fr','vizier.cds.unistra.fr','vizier.nao.ac.jp']:
        yield 'table-'+host,make('https://'+host+'/viz-bin/asu-tsv',**{'-source':'J/ApJS/227/3','-c':f'{a} {b}','-c.rs':25,'-out.add':'_r,_RAJ,_DEJ'})
def ned(data):
    out=[]
    for t in parse(io.BytesIO(data)).iter_tables():
        if t.array is None:continue
        for v in t.array:
            if len(v)<7:continue
            try:
                x,y=float(v[2]),float(v[3])
                out.append(dict(id=v[1],ra=x,dec=y,z=v[6],sep=np.hypot((x-a)*2394,(y-b)*3600)))
            except (TypeError,ValueError):pass
    return sorted(out,key=lambda r:r['sep'])
def get(t):
    tag,url=t
    meta=dict(key=tag,url=url,sha='',status='',size='',info='')
    try:
        r=requests.get(url,timeout=50)
        meta.update(status=r.status_code,sha=hashlib.sha256(r.content).hexdigest(),size=len(r.content))
        r.raise_for_status()
        doc=r.content
        if tag.startswith('ned'):
            rows=ned(doc)
            meta['info']=str(len(rows))+' rows'
            if rows:save(tag+'.csv',rows)
            else:print(tag,r.text[:115],r.text[-240:],flush=True)
        else:
            meta['info']=' '.join(r.text[:100].split())
            if len(doc)<5000000 and not '<html' in r.text[:300].lower():(cache/('west-'+tag)).write_bytes(doc)
    except Exception as e:meta['info']=str(e)[:115]
    print(tag,meta['status'],meta['size'],meta['info'],flush=True)
    return meta
if __name__=='__main__':
    rows=ned((cache/'prior-NED').read_bytes())
    if rows:save('cached-ned.csv',rows)
    with ThreadPoolExecutor(3) as pool:save('external.csv',list(pool.map(get,tries())))
