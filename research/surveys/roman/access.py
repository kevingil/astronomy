from query import *
def get_sample():
    row=read('../act-dr11/wide/identity/rom-program.csv')[0]
    u='https://mast.stsci.edu/api/v0.1/Download/file?'+urllib.parse.urlencode(dict(uri=row['dataURL']))
    a=dict(product=row['obs_id'],released=Time(float(row['t_obs_release']),format='mjd').iso,status=row['dataRights'],url=u,http='',response='',sha='',size='')
    try:
        with requests.get(u,stream=True,headers={'Range':'bytes=0-4095'},timeout=45) as r:
            b=next(r.iter_content(4096))
            a.update(http=r.status_code,response=str(b[:42]),sha=hashlib.sha256(b).hexdigest(),size=r.headers.get('Content-Range',r.headers.get('Content-Length')))
            print(r.status_code,r.url[:56],b[:85])
    except Exception as e:a['response']=repr(e)[:90]
    save('sample.csv',[a])
if __name__=='__main__':get_sample()
