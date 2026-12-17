from survey import *
def choose():
    jobs={}
    for t in sorted(read('frames.csv'),key=lambda q:q['file_name']):
        k=t['file_name'].rsplit('_',1)[0]
        jobs[k]=t
    return [jobs[k] for k in sorted(jobs)]
def framehead(t):
    raw=chunk(t,0,17280)
    p,n=hdr(raw)
    q,k=hdr(raw,n)
    assert q['EXTNAME']=='DET11.SCI' and n==8640 and k==14400
    return dict(oid=t['science_frame_oid'],obs=t['observation_id'],date=p['DATE-OBS'],ptg=p['PTGID'],angle=p['GWA_POS'],tilt=p['GWA_TILT'],pa=p['SIR_PA'],cd11=q['CD1_1'],cd12=q['CD1_2'],cd21=q['CD2_1'],cd22=q['CD2_2'],sha=hashlib.sha256(raw).hexdigest())
def astrometry(row,h):
    w=WCS(naxis=2)
    w.wcs.crpix=[float(row[k]) for k in ('crpix1','crpix2')]
    w.wcs.crval=[float(row[k]) for k in ('crval1','crval2')]
    w.wcs.ctype=['RA---TAN','DEC--TAN']
    w.wcs.cd=np.array([float(h[k]) for k in ['cd11','cd12','cd21','cd22']]).reshape(2,2)
    return w
def geom(h):
    out=[]
    for t in read('geometry.csv'):
        if t['sir_science_frame_oid']!=str(h['oid']):continue
        w=astrometry(t,h)
        a,b=w.all_world2pix(x0,y0,0)
        out.append(dict(oid=h['oid'],det=t['detector_id'],x=float(a),y=float(b),edge=min(float(a),float(b),2039-float(a),2039-float(b))))
    return sorted(out,key=lambda t:-t['edge'])
def fetch(t):
    for i in range(3):
        try:
            h=framehead(t);a=geom(h)[0]
            print(h['oid'],h['angle'],a['det'],round(a['x']),round(a['y']),flush=True)
            return dict(h,**a)
        except Exception as e:
            if i==2:print('failed',e,flush=True)
if __name__=='__main__':
    tasks=choose()
    old=read('headers.csv') if Path('headers.csv').exists() else []
    todo=[t for t in tasks if not any(a['oid']==t['science_frame_oid'] for a in old)]
    with ThreadPoolExecutor(3) as pool:
        for a in pool.map(fetch,todo):
            if a:
                old.append(a)
                save('headers.csv',old)
