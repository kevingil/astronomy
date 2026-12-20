from match import *
from astropy.table import Table
from known import search
def fetch(q):
    a,b=q['ra'],q['dec']
    cmd=f"SELECT TOP 20 source_id,ra,dec,parallax,parallax_error,pmra,pmdec,phot_g_mean_mag FROM gaiadr3.gaia_source WHERE 1=CONTAINS(POINT('ICRS',ra,dec),CIRCLE('ICRS',{a},{b},0.001))"
    params=dict(REQUEST='doQuery',LANG='ADQL',FORMAT='csv',QUERY=cmd)
    rows=[]
    for base in ['https://gea.esac.esa.int/tap-server/tap/sync','https://gaia.aip.de/tap/sync']:
        row=dict(url=requests.Request('GET',base,params=params).prepare().url,status='',sha='',n='',error='')
        rows.append(row)
        try:
            r=requests.get(base,params=params,timeout=35)
            row.update(status=r.status_code,sha=hashlib.sha256(r.content).hexdigest())
            r.raise_for_status()
            assert 'source_id' in r.text.lower()[:120]
            data=list(csv.DictReader(io.StringIO(r.text)))
            row.update(n=len(data))
            if data:store('gaia.csv',data)
            break
        except Exception as e:row['error']=str(e)[:110]
    store('gaia-queries.csv',rows)
if __name__=='__main__':
    rows=table('summary.csv')
    t=rows[6]
    d=coords(rows).separation(coords([t])).arcsec
    store('aliases.csv',[dict(separation=s,**r) for r,s in zip(rows,d) if s<1])
    mags=[]
    for r in table('matches.csv'):
        if r['trial']!='6':continue
        cat=Table.read(folder/r['name'],format='ascii.ecsv')
        val=cat[cat['label']==int(r['id'])][0]
        mags.append(dict(name=r['name'],label=r['id'],sep=r['sep'],ab=val['aper_total_abmag'],major=val['semimajor_sigma'],minor=val['semiminor_sigma']))
    store('photometry.csv',mags)
    t.update(id='6')
    meta,hits=search(t)
    store('bright-query.csv',[meta])
    if hits:store('bright-known.csv',hits)
    fetch(t)
