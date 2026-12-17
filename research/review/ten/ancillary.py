from fetch import *
def tap(url,q):return url,dict(REQUEST="doQuery",LANG="ADQL",FORMAT="csv",QUERY=q)
def ancillary():
    for i,k in enumerate(keys):
        a,b=positions[k]
        for tag,tab,x,y,cols in [('fiber','desi_dr1.zpix','mean_fiber_ra','mean_fiber_dec','z,zwarn'),('sdss','sdss_dr17.specobj','ra','dec','z')]:
            yield tag+str(i),*tap('https://datalab.noirlab.edu/tap/sync',f'SELECT TOP 40 {x},{y},{cols} FROM {tab} WHERE {x} BETWEEN {a-.005} AND {a+.005} AND {y} BETWEEN {b-.003} AND {b+.003}')
    for file in ['jw06368004001_01_msa.fits','jw06368007001_02_msa.fits']:
        yield file,'https://mast.stsci.edu/api/v0.1/Download/file?uri=mast:JWST/product/'+file,None
    for i in xids:
        a,b=positions[keys[i]]
        for layer,bands in [('ls-dr11','griz'),('ls-dr10','grz')]:
            yield layer+str(i),'https://www.legacysurvey.org/viewer/fits-cutout',dict(ra=a,dec=b,size=180,pixscale=.262,layer=layer,bands=bands)
        yield f'ps{i}','https://catalogs.mast.stsci.edu/api/v0.1/panstarrs/dr2/stack.csv',dict(ra=a,dec=b,radius=.003,columns='[objID,raStack,decStack,gPSFMag,rPSFMag,iPSFMag,zPSFMag,yPSFMag,primaryDetection]')
        for tab in ['ls_dr10.tractor','ls_dr11.tractor','des_dr2.main']:
            names='ra,dec'
            x,y=names.split(',')[:2]
            yield tab+str(i),*tap('https://datalab.noirlab.edu/tap/sync',f'SELECT TOP 40 {names} FROM {tab} WHERE {x} BETWEEN {a-.005} AND {a+.005} AND {y} BETWEEN {b-.003} AND {b+.003}')
        yield 'wise'+str(i),*tap('https://irsa.ipac.caltech.edu/TAP/sync',f"SELECT TOP 50 source_name,ra,dec,w1mpro,w2mpro FROM catwise_2020 WHERE 1=CONTAINS(POINT('ICRS',ra,dec),CIRCLE('ICRS',{a},{b},0.004))")
    for i in [1,2,5]:
        for t in json.loads((TEMP/f'mast{i}').read_text())['data']:
            if t['instrument_name']=='NIRSPEC/MSA':
                yield 'prod'+str(t['obsid']),'https://mast.stsci.edu/api/v0/invoke',dict(request=json.dumps(dict(service='Mast.Caom.Products',params=dict(obsid=str(t['obsid'])),format='json',pagesize=10000,page=1)))
    for i in [0,1,2,5,6,9]:
        a,b=positions[keys[i]]
        yield 'raw'+str(i),*tap('https://archive.eso.org/tap_obs/sync',f"SELECT TOP 10000 instrument,prog_id,object,ins_mode,dp_id,ra,dec FROM dbo.raw WHERE ra BETWEEN {a-.05} AND {a+.05} AND dec BETWEEN {b-.035} AND {b+.035} AND dp_cat='SCIENCE' AND instrument IN ('XSHOOTER','ERIS','SINFONI','KMOS','SOFI','FORS2')")
if __name__=='__main__':
    with ThreadPoolExecutor(5) as pool:list(pool.map(fetch,ancillary()))
