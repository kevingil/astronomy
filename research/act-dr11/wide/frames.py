from nearest import *
def pad(n):return (n+2879)//2880*2880
def hdr(raw,offset=0):
    i=next(i for i in range(offset,min(offset+240000,len(raw)),80) if raw[i:i+8]==b'END     ')
    h=offset+pad(i+80-offset)
    return fits.Header.fromstring(raw[offset:h]),h
def one(t):
    name=t['file_name']
    path=url('https://eas.esac.esa.int/sas-dd/data',TAPCLIENT='ASTROQUERY',RELEASE='q1',FILE_NAME=name,RETRIEVAL_TYPE='FILE')
    m=dict(name=name,url=path,status='',sha='',n='',hdu='',rows='',err='')
    near=[];count=0;total=0
    try:
        r=requests.get(path,timeout=145)
        m.update(status=r.status_code,sha=hashlib.sha256(r.content).hexdigest(),n=len(r.content))
        r.raise_for_status()
        raw=r.content
        primary,p=hdr(raw)
        while p<len(raw):
            h,s=hdr(raw,p)
            assert h['EXTNAME']=='LDAC_IMHEAD'
            im=fits.Header.fromstring(raw[s:s+h['NAXIS1']])
            tab,u=hdr(raw,s+pad(h['NAXIS1']*h['NAXIS2']))
            assert tab['EXTNAME']=='LDAC_OBJECTS'
            p=u+pad(tab['NAXIS1']*tab['NAXIS2'])
            count+=1
            total+=tab['NAXIS2']
            with fits.open(io.BytesIO(primary.tostring().encode()+tab.tostring().encode()+raw[u:p]),memmap=False) as f:
                a=f[1].data
                pts=xy(a['ALPHA_J2000'],a['DELTA_J2000'])
                ok=np.all(abs(pts)<43,axis=1)
                if not ok.any():continue
                ds,idx=cKDTree(pts[ok]).query(coords)
                for i in np.where(ds<3.5)[0]:
                    z=a[np.flatnonzero(ok)[idx[i]]]
                    near.append(dict(dither=name.split('003622-')[1][:2],detector=im.get('EXTNAME'),hdu=count*2,id=i,dist=round(ds[i],4),number=int(z['NUMBER']),ra=z['ALPHA_J2000'],dec=z['DELTA_J2000'],flags=int(z['FLAGS']),snr=round(float(z['SNR_WIN']),3)))
        m.update(hdu=count,rows=total)
        assert p==len(raw) and count==144
    except Exception as e:m['err']=repr(e)[:140]
    print(name[:31],m['n'],count,total,m['err'],len(near),flush=True)
    return m,near
coords=coor(read('early.csv'))
if __name__=='__main__':
    selected=[t for t in read('qmeta.csv') if t['observation_id']=='3622' and '-1-0000000' in t['file_name']]
    with ThreadPoolExecutor(2) as pool:ans=list(pool.map(one,selected))
    save('exposures.csv',[m for m,q in ans])
    near=sum([q for m,q in ans if not m['err']],[])
    if near:save('close.csv',near)
