from pathlib import Path
import sys,json,csv
sys.path.insert(0,'..')
from prior import *
a,b=62.81975,-48.31593
def jobs():
    for name,q in [('lens','fulltext "0411-4819" AND (fulltext "lensing" OR fulltext "arcs")'),('carbon','fulltext "0411-4819" AND (fulltext "2.66" OR fulltext "2.663" OR fulltext "2.662")'),('sky','fulltext "041116.7" OR fulltext "62.8197"'),('muse','fulltext "0411-4819" AND fulltext "MUSE"')]:
        yield 'C95-'+name,make('https://inspirehep.net/api/literature',q=q,fields='titles,arxiv_eprints,dois',size=150)
    req=dict(service='Mast.Caom.Cone',params=dict(ra=a,dec=b,radius=.0005),format='json',pagesize=2000,page=1)
    yield 'C95-mast',make('https://mast.stsci.edu/api/v0/invoke',request=json.dumps(req))
    yield 'C95-simbad',tap('https://simbad.cds.unistra.fr/simbad/sim-tap/sync',f"SELECT TOP 50 main_id,ra,dec,otype,rvz_redshift FROM basic WHERE 1=CONTAINS(POINT('ICRS',ra,dec),CIRCLE('ICRS',{a},{b},0.003))")
    yield 'C95-vizier',make('https://vizier.cfa.harvard.edu/viz-bin/asu-tsv',**{'-c':f'{a} {b}','-c.rs':2,'-out.max':50,'-out.add':'_r,_RAJ,_DEJ'})
    yield 'C95-ned',make('https://ned.ipac.caltech.edu/srs/ObjectLookup',json=json.dumps(dict(coordinate=dict(ra=a,dec=b,radius=.0008))))
if __name__=='__main__':
    with ThreadPoolExecutor(3) as p:save('queries.csv',list(p.map(fetch,jobs())))
