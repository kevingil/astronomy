from query import *
import re
from concurrent.futures import as_completed
from astropy.coordinates import angular_separation
from matplotlib.path import Path as Outline

def separation(a,b,c,d):
    return float(np.degrees(angular_separation(*np.radians([a,b,c,d]))))

def targets():
    for t in read('../cases.csv'):
        if t['status'] not in ('Reopen','Hold','Watch','Gas only'):continue
        matches=re.findall(r'(\d+\.\d+)\s+([-+]?\d+\.\d+)',t['position'])
        for i,(a,b) in enumerate(matches):
            yield t['id']+(f' [{i+1}]' if len(matches)>1 else ''),float(a),float(b)
    yield 'SPT 242',62.80317584,-48.31678627
    yield 'ACT 200',63.547706,-46.207190
    yield 'ACT 192 refined',63.5537346,-46.2073575
    yield 'Control WFI07',58.5668791,-49.0480303
    if Path('extra.csv').exists():
        for t in read('extra.csv'):yield t['target'],float(t['ra']),float(t['dec'])
def groups():
    g={}
    for k,a,b in targets():
        p=next((t for t in g if separation(a,b,*t)<.09),(a,b))
        g.setdefault(p,[]).append((k,a,b))
    return g
def inside(a,b,region):
    if not re.match('^POLYGON ',region or ''):raise ValueError(region)
    c,d=np.radians(np.array(region.split()[1:],float).reshape(-1,2)).T
    u=c-np.radians(a);q=np.radians(b)
    z=np.sin(d)*np.sin(q)+np.cos(d)*np.cos(q)*np.cos(u)
    x=np.cos(d)*np.sin(u)/z
    y=(np.cos(q)*np.sin(d)-np.sin(q)*np.cos(d)*np.cos(u))/z
    return bool(np.all(z>0) and Outline(np.stack([x,y],1)).contains_point([0,0]))
def visit(t):
    (a,b),pts=t
    r=round(max(separation(a,b,c,d) for k,c,d in pts)+.0015,7)
    data=[];log=[]
    for page in range(1,101):
        for trial in range(3):
            try:
                z,m=query(a,b,r,4000,page)
                break
            except Exception:
                if trial==2:raise
                time.sleep(2)
        log.append(dict(ra=a,dec=b,radius=r,**m))
        data+=z['data']
        if len(data)>=m['total']:break
    assert len(data)==m['total']
    out=[]
    for k,c,d in pts:
        hits=[x for x in data if inside(c,d,x['s_region'])]
        pub=[x for x in hits if x['dataRights']=='PUBLIC']
        out.append(dict(target=k,ra=c,dec=d,cone_ra=a,cone_dec=b,records=len(data),inside=len(hits),public=len(pub),programs=' '.join(sorted(set(str(x['proposal_id']) for x in pub))),filters=' '.join(sorted(set(str(x['filters']) for x in pub))),sample=pub[0]['dataURL'] if pub else ''))
    return log,out
def main():
    log=read('cones.csv') if Path('cones.csv').exists() else []
    out=read('coverage.csv') if Path('coverage.csv').exists() else []
    done={x['target'] for x in out}
    with ThreadPoolExecutor(4) as pool:
        jobs={pool.submit(visit,(p,pts)):pts for p,pts in groups().items() if any(t[0] not in done for t in pts)}
        for job in as_completed(jobs):
            pts=jobs[job]; names=[t[0] for t in pts]
            try:
                logs,rows=job.result()
                log=[x for x in log if (float(x['ra']),float(x['dec']))!=pts[0][1:]]+logs
                out=[x for x in out if x['target'] not in names]+rows
                print(names[0],len(names),rows[0]['records'],sum(x['inside'] for x in rows),flush=True)
                save('cones.csv',log);save('coverage.csv',out)
            except Exception as e:print('FAILED',names[0],str(e)[:120],flush=True)
if __name__=='__main__':main()
