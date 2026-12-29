from lines import *
def get():
    for r in read(ROOT/'lines/5100/inputs.csv')+read(ROOT/'lines/nancy/Nancy-inputs.csv'):
        if r['sha256']:yield 'exact'+r['obs'],r['url'],None
    for i in [1,2,6,5,9]:
        for r in read(TEMP/f'eso{i}'):
            if r['instrument_name']!='MUSE' or not r['obs_id'].isdigit():continue
            oid=r['obs_id']
            if oid in ['4014359','4014364','4014367','4014339','4014342']:continue
            for wave in {1:[5100],2:[5274],5:[7382,5578],6:[4863,8226],9:[7421]}[i]:
                a,b=positions[keys[i]]
                yield f'{oid}-{wave}','https://dataportal.eso.org/dataPortal/soda/sync',dict(ID=r['access_url'].split('ID=')[-1],CIRCLE=f'{a} {b} 0.002',BAND=f'{(wave-80)*1.e-10:.8e} {(wave+80)*1.e-10:.8e}')
if __name__=='__main__':
    with ThreadPoolExecutor(4) as pool:list(pool.map(fetch,get()))
