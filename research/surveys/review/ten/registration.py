from ancillary import *
def tasks():
    for i in [1,2,6,5,9]:
        a,b=positions[keys[i]]
        yield f'wide{i}','https://www.legacysurvey.org/viewer/fits-cutout',dict(ra=a,dec=b,size=360,pixscale=.2,layer='ls-dr11',bands='griz')
        for r in read(TEMP/f'eso{i}'):
            id=r['obs_id']
            if r['instrument_name']!='MUSE' or not id.isdigit() or id in ['4014359','4014364','4014367','4014339','4014342']:continue
            yield 'ref'+id,'https://dataportal.eso.org/dataPortal/soda/sync',dict(ID=r['access_url'].split('ID=')[-1],CIRCLE=f'{a} {b} 0.009',BAND='7.15e-7 7.31e-7')
if __name__=='__main__':
    with ThreadPoolExecutor(4) as pool:list(pool.map(fetch,tasks()))
