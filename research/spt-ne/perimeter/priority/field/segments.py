from details import *
import numpy as np
from astropy.io import fits
from astropy.wcs import WCS
bg=(62.80337538,-48.31696603)
def request(t,style='GET'):
    k=t['segmentation_map_oid']
    path=t['file_path']+'/'+t['file_name']
    endpoint='https://eas.esac.esa.int/sas-cutout/cutout'
    params=dict(TAPCLIENT='ASTROQUERY',FILEPATH=path,POS=f'CIRCLE,{ra:.8f},{dec:.8f},0.0025')
    url=make(endpoint,**params)
    if style=='file':
        url=make('https://eas.esac.esa.int/sas-dd/data',TAPCLIENT='ASTROQUERY',RELEASE=t['release_name'].lower(),FILE_NAME=t['file_name'],RETRIEVAL_TYPE='FILE')
    meta=dict(oid=k,url=url,method=style,status='',sha='',size='',description='',error='')
    try:
        if style=='POST':r=requests.post(endpoint,data=params,timeout=25,stream=True)
        elif style=='file':r=requests.get(url,timeout=25,stream=True,headers={'Range':'bytes=0-17279'})
        else:r=requests.get(url,timeout=25,stream=True)
        with r:
            meta['status']=r.status_code
            doc=next(r.iter_content(524288))
            meta.update(sha=hashlib.sha256(doc).hexdigest(),size=len(doc),description=doc[:100].decode('ascii',errors='replace') if not doc.startswith(b'SIMPLE') else 'FITS')
            assert doc.startswith(b'SIMPLE'),meta['description']
            if style!='file':
                assert len(doc)<524288
                Path(f'seg-{k}.fits').write_bytes(doc)
            else:print(fits.Header.fromstring(doc)[:10].tostring(sep='\n',padding=False))
    except Exception as e:meta['error']=str(e)[:140] or 'unexpected response'
    print(k,style,meta['status'],meta['size'],meta['description'][:50],meta['error'][:50],flush=True)
    return meta
def bdd():
    values=','.join(sorted({t['basic_download_data_oid'] for k in ['deep_visits','deep_survey','wide_survey'] for t in read('details-'+k+'.csv')}))
    sql=f"SELECT TOP 100 basic_download_data_oid,product_type,product_id,observation_id_list,tile_index_list FROM dr1.basic_download_data WHERE basic_download_data_oid IN ({values})"
    return fetch(('provenance',tap(eas,sql)))
if __name__=='__main__':
    t=read('seg.csv')[0]
    trials=[request(t)]
    if trials[-1]['error']:trials.append(request(t,'POST'))
    if trials[-1]['error']:trials.append(request(t,'file'))
    save('segment-tests.csv',trials)
    save('provenance-query.csv',[bdd()])
