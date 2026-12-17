from deep import *
ids=','.join(sorted({q['id'] for q in read('euclid.csv')}))
def run():
    rows=[]
    for version in ['dr1','q1']:
        url=tap(api,f"SELECT TOP 500 * FROM euclid.objectid_spectrafile_association_{version} WHERE objectid IN ({ids})")
        key='C95-sfiles-'+version
        rows.append(fetch((key,url)))
        path=cache/('prior-'+key)
        if path.exists() and path.read_text().startswith('objectid,'):
            t=read(path)
            if t:save(version+'-spectra.csv',t)
            print(version,len(t))
    save('spectra-files.csv',rows)
if __name__=='__main__':run()
