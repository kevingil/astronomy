from archive import *
def urls(which='q1'):
    for t in read(which+'fr.csv'):
        if t['instrument_name']=='VIS' and float(t['duration'])>500:
            yield t['frame_seq'],t['file_name'].split('003607-')[1][:2],make('https://eas.esac.esa.int/sas-dd/data',TAPCLIENT='ASTROQUERY',RELEASE=which,FILE_NAME=t['file_name'],RETRIEVAL_TYPE='FILE')
def get(url,start,n):
    with requests.get(url,headers={'Range':f'bytes={start}-{start+n-1}'},stream=True,timeout=50) as r:
        assert r.status_code==206 and r.headers.get('Content-Range','').startswith(f'bytes {start}-{start+n-1}/'),(r.status_code,r.headers.get('Content-Range'))
        a=r.content
        assert len(a)==n
        return a
def head(raw):
    i=next(i for i in range(0,len(raw),80) if raw[i:i+8]==b'END     ')
    return fits.Header.fromstring(raw[:(i//2880+1)*2880])
if __name__=='__main__':
    for which in ['q1','dr1']:
        url=next(u for i,j,u in urls(which) if j=='00')
        a=get(url,0,144000)
        h=head(a)
        n=len(h.tostring())
        g=head(a[n:])
        print(which,n,len(g.tostring()),h.get('NEXTEND'),[(j,g.get(j)) for j in 'XTENSION NAXIS1 NAXIS2 PCOUNT ZIMAGE ZNAXIS1 ZNAXIS2 EXTNAME BITPIX EXTVER CRVAL1 CRVAL2'.split()])
