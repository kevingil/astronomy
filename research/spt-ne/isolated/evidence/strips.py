from detector import *
def item(job):
    t,b=job
    url=t['url']
    offset=int(t['offset'])+16934400*b
    g=head(get(url,offset,14400))
    u,v=[float(t[k]) for k in 'uv']
    if b==0:assert np.allclose([u,v],WCS(g).celestial.all_world2pix(ra,dec,0))
    assert g['EXTNAME']==t['name'][:-3]+['SCI','RMS','FLG'][b] and g['NAXIS1']==2048 and size(g)==16934400
    i,j=np.rint([u,v]).astype(int)
    first=offset+len(g.tostring())+(j-32)*8192
    raw=get(url,first,65*8192)
    z=np.frombuffer(raw,dtype='>i4' if b==2 else '>f4').reshape(65,2048)[:,i-32:i+33].astype(float)*g.get('BSCALE',1)+g.get('BZERO',0)
    print(t['j'],b,np.percentile(z,[5,50,95]),z[32,32],flush=True)
    row=dict(j=t['j'],b=b,name=g['EXTNAME'],head=offset,start=first,n=len(raw),sha=hashlib.sha256(raw).hexdigest(),x=u-i,y=v-j,zp=g.get('MAGZEROP'),exptime=g.get('EXPTIME'),unit=g.get('BUNIT'))
    return row,z
if __name__=='__main__':
    jobs=[(t,b) for t in read('predictxy.csv') if t['j']!='03' for b in [0,1,2]]
    with ThreadPoolExecutor(3) as pool:r=list(pool.map(item,jobs))
    save('strips.csv',[t for t,z in r])
    np.savez_compressed('strips.npz',**{t['j']+str(t['b']):z for t,z in r})
