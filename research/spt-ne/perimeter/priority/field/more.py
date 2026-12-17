from zen import *
from priority import release
from literature import check
def jobs():
    for label,q in [('eclipse','titles.title:(Euclid AND ECLIPSE)'),('lens','titles.title:(Euclid AND (lenses OR "lens catalogue" OR "lens catalog"))'),('south2','"SPT-CLJ0411" OR "ACT-CLJ0411" OR "J0411.2−4819" OR "J0411−4819"')]:
        yield label,make('https://api.datacite.org/dois',query=q,**{'page[size]':100})
if __name__=='__main__':
    with ThreadPoolExecutor(3) as pool:
        x=list(pool.map(release,jobs()))
        save('follow-requests.csv',[t for t,_ in x])
        save('follow-releases.csv',[q for _,d in x for q in d])
        for k in [17087034,24407966,19260200]:
            try:print(k,[(t['name'],t['size']) for t in index(k)][:9],flush=True)
            except Exception as e:print(e)
        scans=list(pool.map(check,[(k,'') for k in ['2503.15317','2503.15325','2503.15327','2611.15877','2603.28580','2503.15326']]))
        save('more-papers.csv',[m for m,_ in scans])
        save('more-text.csv',[t for _,rows in scans for t in rows])
