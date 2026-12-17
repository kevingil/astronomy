"""Audit the local DR11 scene at 84 using only the public stacked images."""
import sys
sys.path.insert(0,'..')
from retrieve import *
brick='0626m482'
root='https://portal.nersc.gov/cfs/cosmo/data/legacysurvey/dr11/south/coadd/062/'+brick
ra,dec=62.804145,-48.317131
def get(job):
    kind,b=job
    url=f'{root}/legacysurvey-{brick}-{kind}-{b}.fits.fz'
    u=cache/f'blend-{kind}-{b}.npz'
    if u.exists():return read(u.with_suffix('.csv'))[0]
    for i in range(3):
        try:
            r=requests.get(url,timeout=90)
            print(kind,b,r.status_code,len(r.content),flush=True)
            if not r.ok and r.status_code==404:return None
            r.raise_for_status()
            with fits.open(io.BytesIO(r.content)) as hd:
                h=hd[1].header
                w=WCS(h).celestial
                x,y=np.rint(w.all_world2pix(ra,dec,0)).astype(int)
                p,q=int(x)-180,int(y)-180
                a=hd[1].section[q:q+361,p:p+361]
                assert a.shape==(361,361)
                np.savez_compressed(u,m=a,h=w.to_header().tostring(),x=p,y=q)
                row=dict(kind=kind,band=b,url=url,sha=hashlib.sha256(r.content).hexdigest(),sub=hashlib.sha256(a.tobytes()).hexdigest())
                save(u.with_suffix('.csv'),[row])
                return row
        except Exception as e:
            print(kind,b,str(e)[:130],flush=True)
            if i==2:raise
            time.sleep(3)
if __name__=='__main__':
    if get(('image','r')):
        with ThreadPoolExecutor(2) as pool:data=list(pool.map(get,[(k,b) for k in ['image','model','invvar'] for b in 'rgiz']))
        save('data.csv',[t for t in data if t])
