from catalogue import *
row=next(t for t in read('field-products.csv') if 'CATALOG-PSF-VIS' in t['uri'])
url='https://irsacloud.ipac.caltech.edu/'+row['uri']
def get(start,length):
    with requests.get(url,headers={'Range':f'bytes={start}-{start+length-1}'},timeout=55,stream=True) as r:
        assert r.status_code==206 and r.headers['Content-Range'].startswith(f'bytes {start}-{start+length-1}/')
        assert len(r.content)==length
        return r.content
def table():
    data=get(0,17280)
    h=fits.Header.fromstring(data[2880:])
    offset=len(h.tostring())+2880
    assert h['STMPSIZE']==21 and h['NAXIS1']==5313
    top=offset+(5313**2*4+2879)//2880*2880
    g=fits.Header.fromstring(get(top,5760))
    assert g['NAXIS1']==56 and g['NAXIS2']==63904
    payload=get(top+len(g.tostring()),56*g['NAXIS2'])
    t=np.frombuffer(payload,dtype='>f8').reshape(-1,7)
    dist=np.hypot(*rel(t[:,4],t[:,5]))
    ix=np.argsort(dist)
    print(t[:3],ix[:4],t[ix[:4]],dist[ix[:4]],flush=True)
    with open('/tmp/peak89-psfhash','w') as f:f.write(hashlib.sha256(payload).hexdigest())
    save('psfnear.csv',[dict(row=i,xcenter=t[i,0],ycenter=t[i,1],x=t[i,2],y=t[i,3],ra=t[i,4],dec=t[i,5],fwhm=t[i,6],sep=dist[i]) for i in ix[:15]])
if __name__=='__main__':table()
def model():
    from morph import fit_stamp,widths
    from scipy.ndimage import fourier_shift
    import injections
    stars=read('psfnear.csv')[:4]
    save('psf-data.csv',[dict(url=url,sha=open('/tmp/peak89-psfhash').read().strip())])
    m=fits.getdata(cache/'VIS.fits')
    controls=list(injections.controls(406,470))[::4]
    out=[]
    for y in sorted(set(int(float(r['ycenter'])) for r in stars)):
        start=8640+(y-11)*5313*4
        patch=get(start,21*5313*4)
        arr=np.frombuffer(patch,dtype='>f4').reshape(21,-1)
        for t in stars:
            if int(float(t['ycenter']))!=y:continue
            x=int(float(t['xcenter']))
            ps=arr[:,x-11:x+10]
            print(y,x,ps.sum(),np.unravel_index(ps.argmax(),ps.shape),flush=True)
            for r in [5,6,7]:
                p,g,*_=fit_stamp(m,470,406,r)
                mu,model,*_=fit_stamp(ps,10,10,r)
                F=np.fft.fftn(np.pad(ps,12))
                I=np.fft.ifftn(fourier_shift(F,(p[:2]-mu[:2])[::-1])).real[12:-12,12:-12]
                I*=g.sum()/fit_stamp(I,10,10,r)[1].sum()
                ms=[]
                for u,v in controls:
                    d=m[v-10:v+11,u-10:u+11]+I
                    ms.append(np.sqrt(widths(fit_stamp(d,10,10,r)[0]).prod()))
                out.append(dict(row=t['row'],radius=r,start=start,sha=hashlib.sha256(patch).hexdigest(),
                                target=np.sqrt(widths(p).prod()),model=np.sqrt(widths(mu).prod()),
                                shifted=np.sqrt(widths(fit_stamp(I,10,10,r)[0]).prod()),n=len(ms),maximum=max(ms),median=np.median(ms)))
    save('psf-test.csv',out)
if __name__=='__main__':model()
