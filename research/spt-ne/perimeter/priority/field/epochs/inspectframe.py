from priorframes import *
def address(t):
    return make('https://eas.esac.esa.int/sas-dd/data',TAPCLIENT='ASTROQUERY',RELEASE='dr1',FILE_NAME=t['name'],RETRIEVAL_TYPE='FILE')
def inspect(t):
    url=address(t)
    r=requests.get(url,headers={'Range':'bytes=0-86399'},timeout=55)
    assert r.status_code==206
    d=r.content
    h=fits.Header.fromstring(d)
    off=len(h.tostring())
    f=fits.Header.fromstring(d[off:])
    off+=len(f.tostring())
    im=fits.Header.fromstring(d[off:off+f['NAXIS1']])
    off+=(f['NAXIS1']+2879)//2880*2880
    table=fits.Header.fromstring(d[off:])
    print(t['kind'],r.headers['Content-Range'],h.get('NEXTEND'),im.get('NAXIS1'),im.get('CRVAL1'),im.get('CRVAL2'),im.get('EXTNAME'),table['NAXIS1'],table['NAXIS2'],len(table.tostring()),flush=True)
    print([table['TTYPE'+str(i+1)] for i in range(table['TFIELDS'])],flush=True)
if __name__=='__main__':
    for k in ['VIS_STA_CATALOG','VIS_CAL_CATALOG']:
        inspect(next(t for t in read('overlap.csv') if t['kind']==k))
