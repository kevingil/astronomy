from maps import *
def load(t):
    k=t['filter_name']
    u=url('https://eas.esac.esa.int/sas-cutout/cutout',TAPCLIENT='ASTROQUERY',FILEPATH=t['file_path']+'/'+t['file_name'],POS=f'CIRCLE,{x0},{y0},0.008')
    r=requests.get(u,timeout=70)
    r.raise_for_status()
    a,h=fits.getdata(io.BytesIO(r.content),header=True)
    w=WCS(h).celestial
    d=w.pixel_scale_matrix*3600
    print(k,a.shape,d.diagonal(),flush=True)
    out=dict(cd=d)
    positions=[('t',x0,y0)]+[(z['i'],float(z['ra']),float(z['dec'])) for z in read('../peaks.csv') if z['i'] in ('20','22','43')]
    for tag,ra0,dec0 in positions:
        x,y=w.all_world2pix(ra0,dec0,0)
        i,j=np.rint([x,y]).astype(int)
        n=int(np.ceil((5.8 if tag=='t' else 1.9)/abs(d[0,0])))
        z=a[j-n:j+n+1,i-n:i+n+1].astype('f')
        assert z.shape==(2*n+1,2*n+1)
        out[tag]=z
        out['off'+tag]=[x-i,y-j]
    np.savez_compressed(k+'.npz',**out)
    return dict(band=k,url=u,sha=hashlib.sha256(r.content).hexdigest(),width=a.shape[1],scale=abs(d[0,0]))
if __name__=='__main__':
    with ThreadPoolExecutor(3) as pool:save('imaging.csv',list(pool.map(load,read('bands.csv'))))
