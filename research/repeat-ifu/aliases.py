from prior import *
def links():
    for k,q in enumerate(['"J0224-4711" AND "companion"', '"J0224" AND "NIRSpec" AND "outflow"', '"J022426" AND "JWST"', '"4691" AND "NIRSpec" AND "Yang"', '"J0224" AND "ASPIRE" AND "emitter"', '"J0224-4711" AND "merger"']):
        yield 'oa'+str(k),url('https://api.openalex.org/works',search=q,filter='from_publication_date:2023-01-01',per_page=100,select='id,title,doi,publication_year,primary_location')
    for k,q in enumerate(['"J0224-4711"','"ASPIRE" AND "OIII"','"J0224" AND "quasar"']):
        yield 'zen'+str(k),url('https://zenodo.org/api/records',q=q,size=30)
    yield 'astro',url('https://export.arxiv.org/api/query',search_query='(all:"J0224" OR all:"VDES" OR all:"ASPIRE") AND (all:quasar OR all:quasars) AND submittedDate:[202301010000 TO 202612172359]',max_results=120)
    yield 'astro2',url('https://export.arxiv.org/api/query',search_query='(all:"NIRSpec" AND all:"quasar" AND (all:"IFU" OR all:"IFS")) AND submittedDate:[202401010000 TO 202612172359]',max_results=200)
    yield 'perna','https://arxiv.org/pdf/2609.37625'
if __name__=='__main__':
    with ThreadPoolExecutor(3) as p:save('aliases.csv',list(p.map(get,links())))
