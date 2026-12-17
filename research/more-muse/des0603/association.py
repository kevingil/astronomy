from wide import *
ids=','.join(t['object_id'] for t in read(dest/'opt2-carouselwide_survey'))
url=make(api,REQUEST='doQuery',LANG='ADQL',QUERY=f'SELECT TOP 100 * FROM euclid.objectid_spectrafile_association_dr1 WHERE objectid IN ({ids})',FORMAT='csv',MAXREC=10000)
save('link-query.csv',[grab(('paths',url))])
