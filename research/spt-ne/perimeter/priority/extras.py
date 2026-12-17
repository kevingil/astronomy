from survey import *
from astropy.io.votable import parse
def tasks():
    irsa='https://irsa.ipac.caltech.edu/TAP/sync'
    ids=','.join(sorted({t['id'] for t in read('../catalog-distances.csv') if t['survey'] in ['wide_survey','deep_survey','q1'] and float(t['foreground'])<1.2}))
    for label,tab in [('SPE','euclid_dr1_spectro_z_spe_galaxy_candidates_'),('MER','euclid_dr1_mer_catalogue_'),('LINE','euclid_dr1_spectro_line_features_spe_line_features_')]:
        for survey in ['wide_survey','deep_survey' if label=='MER' else 'deep']:
            yield label+'-'+survey,tap(irsa,f"SELECT TOP 500 * FROM {tab}{survey} WHERE object_id IN ({ids})")
    yield 'irsa-schema',tap(irsa,"SELECT table_name FROM TAP_SCHEMA.tables WHERE table_name LIKE 'euclid%mer%' OR table_name LIKE 'euclid%z_spe%' OR table_name LIKE 'euclid%phz%'")
    cross='https://datalab.noirlab.edu/tap/sync'
    yield 'noir-schema',tap(cross,"SELECT TOP 500 table_name FROM TAP_SCHEMA.tables WHERE table_name LIKE '%redshift%' OR table_name LIKE '%specz%' OR table_name LIKE '%delve%' OR table_name LIKE '%gold%'")
    near=f'ra BETWEEN {ra-.0025} AND {ra+.0025} AND dec BETWEEN {dec-.0017} AND {dec+.0017}'
    for name,tab in [('delve','delve_dr2.objects'),('des','des_dr2.main'),('ls9','ls_dr9.tractor'),('ls10','ls_dr10.tractor'),('ls11','ls_dr11.tractor'),('nsc','nsc_dr2.object'),('desi','desi_dr1.zpix'),('desgold','des_y3.gold')]:
        yield name,tap(cross,f'SELECT TOP 40 ra,dec FROM {tab} WHERE {near}')
    for t in ['gaiadr3.galaxy_candidates','gaiadr3.qso_candidates']:
        yield t,tap('https://gea.esac.esa.int/tap-server/tap/sync',f"SELECT TOP 50 source_id,ra,dec FROM {t} WHERE {near}")
    for t in ['II/371/des_dr2','J/ApJS/227/3/table3']:
        yield 'viz-'+t.split('/')[-1],tap('https://tapvizier.cds.unistra.fr/TAPVizieR/tap/sync',f'SELECT TOP 100 * FROM "{t}" WHERE 1=CONTAINS(POINT(\'ICRS\',RAJ2000,DEJ2000),CIRCLE(\'ICRS\',{ra},{dec},0.003))')
def fetch(t):
    k,url=t
    m=dict(source=k,url=url,status='',sha='',bytes='',count='',error='')
    try:
        r=requests.get(url,timeout=48)
        m.update(status=r.status_code,sha=hashlib.sha256(r.content).hexdigest(),bytes=len(r.content))
        r.raise_for_status()
        assert not r.text.lstrip().startswith('<'),r.text[-155:]
        rows=list(csv.DictReader(io.StringIO(r.text)))
        if k.startswith('MER'):
            take='object_id ra dec parent_id segmentation_map_id deblended_flag blended_prob extended_prob det_quality_flag semimajor_axis ellipticity position_angle kron_radius'.split()
            rows=[{c:d.get(c,'') for c in take} for d in rows]
        if rows and 'ra' in rows[0]:
            for d in rows:d['sep']=sep(d['ra'],d['dec'])
            rows.sort(key=lambda d:d['sep'])
        m['count']=len(rows)
        if rows:save(k+'.csv',rows)
    except Exception as e:m['error']=str(e)[:165] or 'unexpected response'
    print(k,m['status'],m['count'],m['error'][:28],flush=True)
    return m
if __name__=='__main__':
    with ThreadPoolExecutor(3) as pool:save('extras.csv',list(pool.map(fetch,tasks())))
