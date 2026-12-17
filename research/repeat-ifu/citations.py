from prior import *
def bibliography():
    for k,q in enumerate(['au:"Prieto_Jimenez"','au:"Prieto-Jiménez"','all:"J0224-4711" OR all:"J0224−4711" OR all:"J0224–4711"','au:"Prieto" AND all:"quasars" AND all:"NIRSpec"']):
        yield 'author'+str(k),url('https://export.arxiv.org/api/query',search_query=q,max_results=90)
    for k,q in enumerate(['Carlota Prieto-Jiménez','Carlota Prieto']):
        yield 'authoroa'+str(k),url('https://api.openalex.org/authors',search=q,per_page=10)
    for k,q in enumerate(['"GA-NIFS" AND "quasars"','"J0224-4711"','"Prieto-Jiménez" AND "quasar"']):
        yield 'authorzen'+str(k),url('https://zenodo.org/api/records',q=q,size=25)
    yield 'authorcross',url('https://api.crossref.org/works',**{'query.author':'Carlota Prieto-Jiménez','query.title':'quasar NIRSpec','rows':25,'select':'title,DOI,author'})
    yield 'authorinsp',url('https://inspirehep.net/api/literature',q='a Prieto-Jimenez, C.',fields='titles,arxiv_eprints',size=100)
    yield 'vizwest',url('https://vizier.cfa.harvard.edu/viz-bin/asu-tsv',**{'-c':'36.109934 -47.191476','-c.rs':3,'-source':'II/371','-out.add':'_r,_RAJ,_DEJ'})
if __name__=='__main__':
    with ThreadPoolExecutor(3) as p:save('citations.csv',list(p.map(get,bibliography())))
