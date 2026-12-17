from catalogue import *
import bz2
root="https://archive.gemini.edu/"
def gather(path):
    url=root+path
    data=dict(path=path,status='',sha='',n='',error='')
    try:
        r=requests.get(url,timeout=55)
        data.update(status=r.status_code,n=len(r.content),sha=hashlib.sha256(r.content).hexdigest())
        r.raise_for_status()
        doc=r.content
        if doc[:3]==b'BZh':doc=bz2.decompress(doc)
        if doc[:6]==b'SIMPLE':
            hd=fits.open(io.BytesIO(doc))
            print(path,[(h.name,getattr(h,'shape',None)) for h in hd],flush=True)
            for h in hd:
                if isinstance(h,fits.BinTableHDU):
                    print(h.columns.names,h.data[0],flush=True)
                    save('mask-'+path.split('/')[-1].split('.')[0]+'.csv',[{col:str(t[col]) for col in h.columns.names} for t in h.data])
            hdr=hd[0].header
            print({k:hdr.get(k) for k in ['OBJECT','EXTNAME','MASKNAME','MASKTYP','MASKLOC','PA','RA','DEC','GRATING','MASKID','DETTYPE','DATALAB']},flush=True)
        elif path.startswith('json'):print(path,[(v['name'],v['object']) for v in r.json() if not v['name'].startswith('S20')],flush=True)
    except Exception as e:data['error']=str(e)[:140]
    print(path,data['status'],data['n'],data['error'],flush=True)
    return data
if __name__=='__main__':
    tasks=['file/GS2012BQ059-15.fits','file/GS2012BQ059-16.fits','jsonsummary/GS2012BQ059-15','file/S20130828S0139.fits','file/S20131107S0102.fits']
    with ThreadPoolExecutor(2) as pool:save('gemini.csv',list(pool.map(gather,tasks)))
    for label,more in [('masks',['file/GS2012BQ059-15.fits','jsonsummary/GS2012BQ059-16','file/GS2012BQ059-16.fits.bz2','file/GS2012BQ029-16.fits','jsonsummary/GS-2012B-Q-59/MASK']),('older-masks',['file/GS2011AC003-13.fits','file/GS2011AC003-14.fits'])]:
        with ThreadPoolExecutor(2) as pool:save(label+'.csv',list(pool.map(gather,more)))
