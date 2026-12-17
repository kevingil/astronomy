from datalab import *
def run():
    q="SELECT id,ra,dec,gmag,imag,ndetg,ndeti,flags,class_star FROM nsc_dr2.object WHERE q3c_radial_query(ra,dec,62.80317584,-48.31678627,0.042) AND ndetg>=5 AND ndeti>=6 AND flags=0 AND imag BETWEEN 17 AND 22 ORDER BY q3c_dist(ra,dec,62.80317584,-48.31678627) LIMIT 51"
    m,r=sql('objects',q)
    save('ref-query.csv',[m])
    if not r:return
    save('ref-objects.csv',r)
    ids=[t['id'] for t in r if t['id']!='171821_236']
    assert all(v.replace('_','').isnumeric() for v in ids)
    u="SELECT ra,dec,objectid,filter,exposure,ccdnum,flags FROM nsc_dr2.meas WHERE filter IN ('g','i') AND objectid IN ("+','.join("'"+v+"'" for v in ids)+")"
    n,d=sql('meas',u)
    if d:save('ref-meas.csv',d)
    save('ref-query.csv',[m,n])
if __name__=='__main__':run()
