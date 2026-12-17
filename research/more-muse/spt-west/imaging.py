from prepare import *
def fetch(job):
    key,url=job
    row=dict(key=key,url=url,status='',size='',sha='',error='')
    try:
        r=requests.get(url,timeout=100)
        row.update(status=r.status_code,size=len(r.content))
        r.raise_for_status()
        (dest/key).write_bytes(r.content)
        row['sha']=hashlib.sha256(r.content).hexdigest()
        print(key,len(r.content),r.content[:65],flush=True)
    except Exception as e:row['error']=str(e)[:150]
    return row
def jobs():
    a,b=gs.a,gs.b
    for layer in ['ls-dr11','ls-dr10']:
        yield layer+'.fits',make('https://www.legacysurvey.org/viewer/fits-cutout',ra=a,dec=b,size=240,pixscale=.2,layer=layer,bands='griz')
        yield layer+'.json',make('https://www.legacysurvey.org/viewer/cat.json',ralo=a-.012,rahi=a+.012,declo=b-.009,dechi=b+.009,layer=layer)
    for key,tab,url in [('hst','hst.observation','https://hst.esac.esa.int/tap-server/tap/sync'),('jwst','jwst.observation','https://jwst.esac.esa.int/server/tap/sync')]:
        query=f"SELECT TOP 100 * FROM {tab} WHERE 1=CONTAINS(POINT('ICRS',{a},{b}),s_region)"
        yield key+'.csv',make(url,REQUEST='doQuery',LANG='ADQL',FORMAT='csv',QUERY=query)
if __name__=='__main__':
    with ThreadPoolExecutor(3) as p:save('imaging.csv',list(p.map(fetch,jobs())))
