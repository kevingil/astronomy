from gather import *
from astropy.table import Table
def response():
    rows=[]
    for chip in ['UVIS1','UVIS2']:
        url=make('https://svo2.cab.inta-csic.es/theory/fps/fps.php',ID='HST/WFC3_'+chip+'.F200LP')
        try:
            r=requests.get(url,timeout=55)
            r.raise_for_status()
            tab=Table.read(io.BytesIO(r.content),format='votable')
            assert len(tab)>50
            name='throughput-'+chip+'.csv'
            save(name,[dict(wave=w,T=t) for w,t in zip(tab['Wavelength'],tab['Transmission'])])
            print(chip,len(tab),max(tab['Transmission']))
            rows.append(dict(chip=chip,url=url,sha=hashlib.sha256(r.content).hexdigest(),error=''))
        except Exception as e:rows.append(dict(chip=chip,url=url,sha='',error=str(e)[:160]))
    save('throughput.csv',rows)
if __name__=='__main__':response()
