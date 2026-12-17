"""Additional Euclid source lists, redshift estimates and the SuperBIT release."""
from extras import *
def jobs():
    irsa='https://irsa.ipac.caltech.edu/TAP/sync'
    ids=','.join(read('MER-'+t+'_survey.csv')[0]['object_id'] for t in ('wide','deep'))
    for label in ('wide_mode','deep_mode'):
        c=f"1=CONTAINS(POINT('ICRS',ra,dec),CIRCLE('ICRS',{ra},{dec},0.0015))"
        yield 'MER-'+label,tap(irsa,f"SELECT TOP 100 * FROM euclid_dr1_mer_catalogue_{label} WHERE {c}")
    for t in ('deep_survey','wide'):
        yield 'phot-'+t,tap(irsa,f"SELECT TOP 100 * FROM euclid_dr1_phz_photo_z_{t} WHERE object_id IN ({ids})")
    yield 'euclid-lists',tap(irsa,"SELECT table_name FROM TAP_SCHEMA.tables WHERE table_name LIKE 'euclid%'")
def doi():
    url='https://archive.stsci.edu/doi/resolve/resolve.html?doi=10.17909/0hsg-dd76'
    r=requests.get(url,timeout=30)
    r.raise_for_status()
    result=' '.join(r.text.split('Display Data:</div>')[1].split('<i>')[1].split('</i>')[0].split())
    save('superbit.csv',[dict(url=url,sha=hashlib.sha256(r.content).hexdigest(),result=result)])
    print(result)
if __name__=='__main__':
    with ThreadPoolExecutor(3) as pool:save('modes.csv',list(pool.map(fetch,jobs())))
    doi()
