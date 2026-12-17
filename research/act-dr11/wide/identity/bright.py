from detectors import *
def retry():
    for tag,column,radius in [('stars','flux_h_templfit',.2),('stars2','flux_h_2fwhm_aper',.22)]:
        q=f"SELECT TOP 2200 right_ascension as ra,declination as dec,{column} as flux FROM dr1.mer_catalogue_deep_survey WHERE 1=CONTAINS(POINT('ICRS',right_ascension,declination),CIRCLE('ICRS',{x0},{y0},{radius})) AND {column}>30"
        r=requests.get(url('https://eas.esac.esa.int/tap-server/tap/sync',REQUEST='doQuery',LANG='ADQL',FORMAT='csv',QUERY=q),timeout=75)
        print(r.status_code,r.text[-400:],flush=True)
        if r.ok:
            save('stars.csv',list(csv.DictReader(io.StringIO(r.text))))
            save('starslog.csv',[dict(url=r.url,sha=hashlib.sha256(r.content).hexdigest())])
            break
if __name__=='__main__':retry()
