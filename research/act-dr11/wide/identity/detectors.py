from pointing import *
def reference():
    sql=f"SELECT TOP 3500 right_ascension AS ra,declination AS dec,flux_h_2fwhm_aper AS h,flux_j_2fwhm_aper AS j FROM dr1.mer_catalogue_deep_survey WHERE 1=CONTAINS(POINT('ICRS',right_ascension,declination),CIRCLE('ICRS',{x0},{y0},0.29)) AND flux_h_2fwhm_aper>30 ORDER BY flux_h_2fwhm_aper DESC"
    save('brightlog.csv',[getlist(('bright',sql))])
def raw(h):
    t=next(t for t in read('frames.csv') if t['science_frame_oid']==h['oid'])
    det=h['det']
    i=int(det[0])-1+4*(int(det[1])-1)
    off=8640+i*49953600
    for rep in range(3):
        try:
            a=chunk(t,off,5760+2040**2*4)
            break
        except Exception as e:
            if rep==2:raise
    g,j=hdr(a)
    assert g['EXTNAME']=='DET'+det+'.SCI' and j==5760,(g['EXTNAME'],j)
    f=np.frombuffer(a,dtype='>f4',offset=j).reshape((2040,2040)).astype('f')
    w=WCS(g).celestial
    m=dict(oid=h['oid'],det=det,url=dataurl(t),offset=off,n=len(a),sha=hashlib.sha256(a).hexdigest())
    return f,w,m
def first():
    h=read('headers.csv')[0]
    f,w,m=raw(h)
    print(m,w.all_world2pix(x0,y0,0),np.nanpercentile(f,[.001,1,10,50,99,99.99]),flush=True)
    from scipy.ndimage import gaussian_filter
    import matplotlib.pyplot as plt
    G=gaussian_filter(np.nan_to_num(f).clip(-70,120),1.8)
    fig,ax=plt.subplots(figsize=(7,7))
    ax.imshow(G,origin='lower',cmap='gray',vmin=-12,vmax=35)
    ax.scatter(*w.all_world2pix(x0,y0,0),facecolors='none',edgecolors='r',s=90)
    plt.savefig('/tmp/first192.jpg',dpi=95)
if __name__=='__main__':
    with ThreadPoolExecutor(2) as p:
        t=p.submit(reference);first();t.result()
