from ancillary import *
def more():
    yield from ancillary()
    for band in ['G.MP9401','R.MP9601','I.MP9702']:
        yield 'CFHT'+band[0],'https://ws.cadc-ccda.hia-iha.nrc-cnrc.gc.ca/caom2ops/sync',dict(ID='cadc:CFHTSG/MegaPipe.685.204.'+band+'.fits',CIRCLE='350.290023 11.990885 0.014')
    for i,k in enumerate(keys):
        a,b=positions[k]
        yield 'cadc'+str(i),*tap('https://ws.cadc-ccda.hia-iha.nrc-cnrc.gc.ca/argus/sync',f"SELECT TOP 150 collection,observationID,instrument_name,productID,dataProductType FROM caom2.Observation AS obs JOIN caom2.Plane AS plane ON obs.obsID=plane.obsID WHERE 1=CONTAINS(POINT('ICRS',{a},{b}),position_bounds) AND dataProductType IN ('spectrum','cube')")
    for i,q in enumerate(['BOSS1244','MUSE-JELS']):
        yield 'literature'+str(i),'https://api.crossref.org/works',{'query.bibliographic':q,'rows':20,'select':'title,DOI'}
if __name__=='__main__':
    with ThreadPoolExecutor(4) as pool:list(pool.map(fetch,more()))
