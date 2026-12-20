from fetch import *
def sources():
    for i in [1,2,6,5,9]:
        a,b=positions[keys[i]]
        for n in read(TEMP/f'eso{i}'):
            if n['instrument_name']!='MUSE' or not n['obs_id'].isdigit():continue
            yield n['obs_id'],'https://dataportal.eso.org/dataPortal/soda/sync',dict(ID=n['access_url'].split('ID=')[-1],CIRCLE=f'{a} {b} 0.00092',BAND='4.79e-7 9.33e-7')
def more():
    for i,obs,file,sha in events():
        if (TEMP/obs).exists():continue
        for ver in (1,2,3):
            url=f'https://heasarc.gsfc.nasa.gov/FTP/chandra/data/byobsid/{obs[-1]}/{obs}/primary/acisf{obs}N00{ver}_evt2.fits.gz'
            fetch((obs,url,None))
            if (TEMP/obs).exists():break
    for name,url,p in jobs():
        if name=='eso4':yield name,url,p
if __name__=='__main__':
    with ThreadPoolExecutor(4) as pool:list(pool.map(fetch,list(sources())+list(more())))
