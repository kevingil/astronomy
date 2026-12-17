from ancillary import *
def checks():
    for i in [1,2]:
        for t in json.loads((TEMP/f'mast{i}').read_text())['data']:
            if t['filters']=='G141' and t['obs_collection']=='HST' and t['dataproduct_type']!='image':
                print(i,t['obsid'],t['obs_id'],t['t_exptime'])
                yield 'wfcprod'+str(i),'https://mast.stsci.edu/api/v0/invoke',dict(request=json.dumps(dict(service='Mast.Caom.Products',params=dict(obsid=str(t['obsid'])),format='json',pagesize=10000,page=1)))
    for i in xids:
        a,b=positions[keys[i]]
        fetch((f'pslist{i}','https://ps1images.stsci.edu/cgi-bin/ps1filenames.py',dict(ra=a,dec=b,filters='grizy',type='stack')))
        for line in (TEMP/f'pslist{i}').read_text().splitlines()[1:]:
            row=line.split()
            yield 'psimg'+str(i)+row[4],'https://ps1images.stsci.edu/cgi-bin/fitscut.cgi',dict(ra=a,dec=b,size=200,format='fits',red=row[7])
if __name__=='__main__':
    with ThreadPoolExecutor(4) as pool:list(pool.map(fetch,checks()))
