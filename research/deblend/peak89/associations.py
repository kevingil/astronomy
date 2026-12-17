from footprints import *
def query_ids():
    ids=','.join(sorted({r['id'] for r in read('nearby.csv') if r['survey'] in ('deep_survey','wide_survey','q1') and float(r['sep'])<5.4}))
    for key,url in list(requests_list())[5:]:
        import urllib.parse as parse
        q=parse.parse_qs(parse.urlsplit(url).query)["QUERY"][0].split(" WHERE")[0].replace("TOP 100", "TOP 500")
        yield key,tap(api,q+f' WHERE object_id IN ({ids})')
    yield 'files',tap(api,f'SELECT TOP 100 * FROM euclid.objectid_spectrafile_association_dr1 WHERE objectid IN ({ids})')
if __name__=='__main__':
    with ThreadPoolExecutor(2) as pool:save('associations.csv',list(pool.map(request,query_ids())))
