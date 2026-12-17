from verify_rows import *
def frame(t):
    name=t['file_name']
    url=make('https://eas.esac.esa.int/sas-dd/data',TAPCLIENT='ASTROQUERY',RELEASE='q1',FILE_NAME=name,RETRIEVAL_TYPE='FILE')
    m=dict(name=name,url=url,date=t['creation_date'],status='',sha='',size='',hdu='',n='',k='',err='')
    out=[]
    try:
        with requests.get(url,stream=True,timeout=110) as r:
            m['status']=r.status_code
            print(name[:32],r.status_code,r.headers.get('Content-Length'),flush=True)
            r.raise_for_status()
            data=b'';init=False;h=hashlib.sha256();n=0;a=0;b=0
            for part in r.iter_content(4*1024**2):
                h.update(part);n+=len(part)
                data+=part
                if not init:
                    assert data.startswith(b'SIMPLE'),data[:70]
                    p=fits.Header.fromstring(data[:256000])
                    data=data[len(p.tostring()):]
                    init=True
                while len(data)>150000:
                    im,g,start=metadata(data[:150000],0)
                    size=start+padding(g['NAXIS1']*g['NAXIS2'])
                    if len(data)<size:break
                    d=np.frombuffer(data,dtype(g),offset=start,count=g['NAXIS2'])
                    dist=near(d)
                    for key,(x,y) in list(coords0.items())[:4]:
                        idx=np.where(np.hypot((d['ALPHA_J2000']-x)*2394,(d['DELTA_J2000']-y)*3600)<1.25)[0]
                        for i in idx:
                            row={v:d[v][i].item() for v in ['NUMBER','ALPHA_J2000','DELTA_J2000','ALPHAWIN_J2000','DELTAWIN_J2000','FLAGS','SNR_WIN','MAG_AUTO']}
                            out.append(dict(file=name,detector=im.get('EXTNAME'),hdu=2*a+2,target=key,dist=np.hypot((row['ALPHA_J2000']-x)*2394,(row['DELTA_J2000']-y)*3600),**row))
                    a+=1;b+=len(d);data=data[size:]
            m.update(sha=h.hexdigest(),size=n,hdu=a,n=b,k=len(out))
            assert not data,(len(data),data[:60])
    except Exception as e:m['err']=repr(e)[:195]
    print(name[:32],m['n'],m['hdu'],m['k'],m['err'],flush=True)
    return m,out
coords0=coords()
if __name__=='__main__':
    rows=[t for t in read('early.csv') if t['observation_id']=='3607' and '-1-0000000' in t['file_name'] and '-03-1-' not in t['file_name']]
    out=[];m=[]
    for t in rows:
        a,b=frame(t)
        m.append(a);out.extend(b)
        save('q1-scan.csv',m)
        if out:save('q1-hits.csv',out)
        if a['status']!=200 or a['err']:break
