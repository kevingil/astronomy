from frames import *
def match(record):
    uri=record['uri']
    tag=uri.split('102021016-')[1].split('_')[0]
    o=dict(key=tag,uri=uri,oid='',stamp='',table='',sep='',oid_sep='',runnerup='',width='',x='',y='',index='',error='')
    try:
        url=root+uri
        b=chunk(url,0,14400)
        h=fits.Header.fromstring(b[2880:])
        n=h['NAXIS1']
        assert h['STMPSIZE']==21 and n==h['NAXIS2']
        start=2880+len(h.tostring())
        off=start+(n*n*4+2879)//2880*2880
        g=fits.Header.fromstring(chunk(url,off,5760))
        assert g['NAXIS1']==56
        body=chunk(url,off+len(g.tostring()),g['NAXIS2']*56)
        o['table']=hashlib.sha256(body).hexdigest()
        data=np.frombuffer(body,dtype='>f8').reshape(-1,7)
        ds=np.hypot((data[:,4]-ra)*2394,(data[:,5]-dec)*3600)
        ix=np.nanargmin(ds)
        cx,cy,x,y,u,v,fwhm=data[ix]
        fitslist=[]
        for t in read('../details-wide_survey.csv')+read('../details-deep_visits.csv'):
            dist=np.hypot((float(t['ra'])-u)*2394,(float(t['dec'])-v)*3600)
            fitslist.append((dist,t['object_id']))
        (delta,oid),(second,other)=sorted(fitslist)[:2]
        o.update(oid=oid,sep=ds[ix],oid_sep=delta,runnerup=second,width=fwhm,x=cx,y=cy,index=ix)
        patch=chunk(url,start+4*n*(int(cy)-11),21*n*4)
        psf=np.frombuffer(patch,dtype='>f4').reshape(21,n)[:,int(cx)-11:int(cx)+10]
        assert np.unravel_index(psf.argmax(),psf.shape)==(10,10)
        o['stamp']=hashlib.sha256(psf.tobytes()).hexdigest()
        np.save('242-psf-'+tag+'.npy',psf)
        print(tag,oid,delta,second,fwhm,flush=True)
    except Exception as e:o['error']=str(e)[:175] or 'failed';print(tag,o['error'],flush=True)
    return o
if __name__=='__main__':
    items=[r for r in read('artifacts.csv') if 'CATALOG-PSF' in r['uri']]
    output=[]
    with ThreadPoolExecutor(3) as pool:
        for row in pool.map(match,items):
            output.append(row)
            save('psf.csv',output)
