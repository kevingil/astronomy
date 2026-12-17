from frames import *
from matplotlib.path import Path as Polygon
def coverage():
    pos=[]
    for t in read('visframes.csv'):
        a=t['stc_s'].split()
        assert a[:2]==['Polygon','J2000']
        xy=np.array(a[2:],float).reshape(-1,2)
        p,q=np.deg2rad(xy.T)
        du=p-np.radians(ra); d=np.radians(dec)
        z=np.sin(d)*np.sin(q)+np.cos(d)*np.cos(q)*np.cos(du)
        x=np.cos(q)*np.sin(du)/z
        y=(np.cos(d)*np.sin(q)-np.sin(d)*np.cos(q)*np.cos(du))/z
        if Polygon(np.column_stack([x,y])).contains_point([0,0]):
            pos.append(dict(obs=t['observation_id'],name=t['file_name'],path=t['file_path'],kind=t['file_path'].split('/')[-2],release=t['file_path'].split('/')[-3]))
    save('overlap.csv',pos)
    return pos
def probe(job):
    k,url=job
    t=dict(k=k,url=url,status='',n='',sha='',snippet='',err='')
    try:
        with requests.get(url,stream=True,headers={'Range':'bytes=0-57599'},timeout=42) as r:
            b=next(r.iter_content(57600))
            t.update(status=r.status_code,n=len(b),sha=hashlib.sha256(b).hexdigest(),snippet=b[:100].decode('ascii','replace').replace(chr(0),''))
            if b.startswith(b'SIMPLE'):
                h=fits.Header.fromstring(b)
                g=fits.Header.fromstring(b[len(h.tostring()):])
                print(k,len(h.tostring()),g.get('NAXIS1'),g.get('NAXIS2'),g.get('EXTNAME'),flush=True)
                Path(k+'.txt').write_text(g.tostring(sep='\n',padding=False).rstrip()+'\n')
    except Exception as e:t['err']=str(e)[:100]
    print(k,t['status'],t['snippet'][:40],t['err'],flush=True)
    return t
def test(pos):
    for kind in ['VIS_STA_CATALOG','VIS_CAL_CATALOG']:
        t=next(r for r in pos if r['kind']==kind)
        for version in ['dr1_'+t['release'].lower(),'dr1']:
            yield kind+version,make('https://eas.esac.esa.int/sas-dd/data',TAPCLIENT='ASTROQUERY',RELEASE=version,FILE_NAME=t['name'],RETRIEVAL_TYPE='FILE')
        yield kind+'irsa',root+'ibe/data/euclid/dr1/'+kind+'/'+t['obs']+'/'+t['name']
if __name__=='__main__':
    pos=coverage()
    print(len(pos),flush=True)
    with ThreadPoolExecutor(3) as pool:save('probes.csv',list(pool.map(probe,test(pos))))
