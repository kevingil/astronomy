from prior95 import *
def requests95():
    for service in ['SIM','NED']:
        row=next(t for t in read(base/'../ab/catalog/requests.csv') if t['field']=='NE' and t['service']==service)
        yield 'C95-'+service+'-small',row['url'].replace('62.814926',str(a)).replace('-48.31519',str(b)).replace('radius=0.92','radius=0.07').replace('0.015277777777777777','0.001')
    for key,query in [('alias','fulltext "SPT-CLJ0411-4819" OR fulltext "J0411-4819"'),('z','fulltext "0411" AND fulltext "4819" AND fulltext "2.663"'),('prog','fulltext "116.28YT" OR fulltext "116.28YT.001"')]:
        yield 'C95-'+key,make('https://inspirehep.net/api/literature',q=query,fields='titles,arxiv_eprints,dois',size=150)
    yield 'C95-open',make('https://api.openalex.org/works',search='"J0411-4819" AND "lensing"',per_page=50)
if __name__=='__main__':
    with ThreadPoolExecutor(3) as p:save('alternate.csv',list(p.map(fetch,requests95())))
