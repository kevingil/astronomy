from prior import *
def follow():
    for n in ['0411-4819','041113','041112.99','041113.00','116.28YT','62.804145','SPT0411']:
        yield 'pr'+n,make('https://api.github.com/search/issues',q=f'repo:macrogrants/skydex is:pr "{n}"')
    for t in read(base/'../ab/catalog/act-archives.csv'):
        if t['name']=='CADC':
            yield 'caom',t['url'].replace('63.5506','62.804145').replace('-46.2075','-48.317131')
    for layer in ['ls-dr10','ls-dr11']:
        yield layer+'-cat',make('https://www.legacysurvey.org/viewer/cat.json',ralo=62.801,rahi=62.807,declo=-48.32,dechi=-48.314,layer=layer)
    for key,url in queries():
        if key in ['cluster','cluster2','all','gaia']:
            yield key+'2',url.replace('62.80416','62.804145').replace('-48.31712','-48.317131').replace('rs=5','rs=3')
        if key in ['LS','DESI','DES','SDSS','NSC']:
            yield key+'2',url.replace('62.79191960162891','62.802').replace('62.83793239837109','62.806').replace('-48.330490000000005','-48.319').replace('-48.29989','-48.315')
    for k in ['DR10','DR11']:
        yield 'tractor'+k,'https://portal.nersc.gov/cfs/cosmo/data/legacysurvey/'+k.lower()+'/south/tractor/062/tractor-0626m482.fits'
    for key,query in [('pos','fulltext "041112.99" OR fulltext "041113.00" OR fulltext "62.804145" OR fulltext "62.80415"'),('field','fulltext "0411-4819" AND fulltext "MUSE"'),('field2','fulltext "0411-4819" AND fulltext "Euclid"')]:
        yield key,make('https://inspirehep.net/api/literature',q=query,fields='titles,arxiv_eprints',size=80)
    for cat in ['II/371/des_dr2','II/363/unwise','II/246/out','II/328/allwise']:
        yield cat.split('/')[1],make('https://vizier.cfa.harvard.edu/viz-bin/asu-tsv',**{'-source':cat,'-c':'62.804145 -48.317131','-c.rs':4,'-out.max':100,'-out.add':'_r,_RAJ,_DEJ'})
if __name__=='__main__':
    with ThreadPoolExecutor(4) as pool:
        save(base/'follow.csv',list(pool.map(fetch,follow())))
