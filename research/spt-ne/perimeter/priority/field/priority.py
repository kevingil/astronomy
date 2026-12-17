from archives import *
import re
def jobs():
    for key,term in [('superposition','(title "overlapping galaxies" OR title "overlap galaxies" OR title "superimposed galaxies" OR title "galaxy pairs" OR title "galaxy mergers") AND (title Euclid OR fulltext "EDF-S" OR fulltext "Euclid Q1")'),('mergers','title Euclid AND (title mergers OR title "galaxy pairs" OR title "close pairs" OR title "blended" OR title "anomaly" OR title "anomalies")'),('mer','fulltext "628033586483169389" OR fulltext "628033555483169418" OR fulltext "628033537483169384" OR fulltext "102021016084992"'),('alias','fulltext "041112.805" OR fulltext "041112.804" OR fulltext "041112.806" OR fulltext "041112.762" OR fulltext "041112.763"'),('lens','title Euclid AND title lenses AND (title "Quick" OR title Q1 OR title "Discovery Engine" OR title "DR1")')]:
        yield 'paper-'+key,make('https://inspirehep.net/api/literature',q=term,fields='titles,arxiv_eprints,dois',size=200)
def release_jobs():
    for key,term in [('spt','"J0411-4819" OR "J0411.2-4819" OR "SPT0411"'),('muse','"116.28YT"'),('pairs','titles.title:(Euclid AND (merger OR pairs OR blended OR anomaly))'),('south','titles.title:("Euclid Deep Field South" OR "EDF-S")'),('known','"Euclid Quick Data Release" AND "Strong Lensing Discovery Engine"')]:
        yield key,make('https://api.datacite.org/dois',query=term,**{'page[size]':60})
def release(t):
    k,url=t
    m=dict(key=k,url=url,status='',sha='',total='',error='')
    data=[]
    try:
        r=requests.get(url,timeout=40)
        m.update(status=r.status_code,sha=hashlib.sha256(r.content).hexdigest())
        r.raise_for_status()
        reply=r.json()
        m['total']=reply['meta']['total']
        for t in reply['data']:
            a=t['attributes']
            data.append(dict(key=k,doi=t['id'],title=a['titles'][0]['title'][:230],date=a['publicationYear'],url=a['url']))
    except Exception as e:m['error']=str(e)[:90]
    print(k,m['total'],m['error'],flush=True)
    return m,data
if __name__=='__main__':
    with ThreadPoolExecutor(3) as pool:
        save('pair-papers.csv',list(pool.map(fetch,jobs())))
        x=list(pool.map(release,release_jobs()))
    save('release-requests.csv',[t for t,_ in x])
    data=[q for _,d in x for q in d]
    if data:save('releases.csv',data)
