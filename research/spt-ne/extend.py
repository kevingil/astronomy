"""Additional data products and alternate endpoints."""
from prior import *
from imaging import cut
import json

def extra():
    for key,url in queries():
        if key in ['cluster','cluster2','all','gaia']:
            yield key+'-cds',url.replace('vizier.cfa.harvard.edu','vizier.cds.unistra.fr')
    for table in ['gaiadr3.gaia_source','gaiadr4.gaia_source']:
        yield table,tap('https://gea.esac.esa.int/tap-server/tap/sync',f"SELECT source_id,ra,dec FROM {table} WHERE 1=CONTAINS(POINT('ICRS',ra,dec),CIRCLE('ICRS',{a},{b},0.002))")
    for key,collection in [('deep','euclid_dr1_deep_DpdMerBksMosaic'),('q1','euclid_DpdMerBksMosaic')]:
        yield key,make('https://irsa.ipac.caltech.edu/SIA',COLLECTION=collection,POS=f'CIRCLE {a} {b} 0.0001',RESPONSEFORMAT='CSV')
    for layer in ['ls-dr10','ls-dr10-model','ls-dr10-resid']:
        yield layer,make('https://www.legacysurvey.org/viewer/fits-cutout',ra=a,dec=b,size=100,pixscale=.2,layer=layer,bands='griz')
    yield 'hst',make('https://mast.stsci.edu/api/v0.1/hsc/v3/summary.json',ra=a,dec=b,radius=.002)
    yield 'ads',make('https://api.adsabs.harvard.edu/v1/search/query',q='full:"0411-4819" AND full:"0.4126"')
    yield 'svo',make('https://svo2.cab.inta-csic.es/theory/fps/fps.php',ID='Euclid/VIS.vis')
    yield 'openalex',make('https://api.openalex.org/works',search='"0411-4819" AND "0.4126"',per_page=10)
    yield 'sky-pr',make('https://api.github.com/search/issues',q='repo:macrogrants/skydex "0411-4819" OR "041113" OR "116.28YT"')
if __name__=='__main__':
    with ThreadPoolExecutor(4) as pool:
        rows=list(pool.map(fetch,extra()))
        save(base/'extended.csv',rows)
        items=[]
        for k in ['deep','q1']:
            for r in read(cache/('prior-'+k)):
                u=r['access_url']
                for key,part in [('Y','BGSUB-MOSAIC-NIR-Y'),('J','BGSUB-MOSAIC-NIR-J'),('Q1','BGSUB-MOSAIC-VIS')]:
                    if part in u and (k=='q1')==(key=='Q1'):
                        items.append((key,u))
        save(base/'extra-images.csv',list(pool.map(lambda p:cut(p,sl=410,destination=cache),items)))
