from archive import *
def one(t):
    oid=t['mosaic_product_oid']
    url=make('https://eas.esac.esa.int/sas-cutout/cutout',TAPCLIENT='ASTROQUERY',FILEPATH=t['file_path']+'/'+t['file_name'],POS=f'CIRCLE,{ra:.8f},{dec:.8f},0.00115')
    q=dict(oid=oid,obs=t['observation_id_list'],url=url,status='',sha='',x='',y='',zp='',err='')
    try:
        r=requests.get(url,timeout=80)
        q.update(status=r.status_code,sha=hashlib.sha256(r.content).hexdigest())
        r.raise_for_status()
        f,h=fits.getdata(io.BytesIO(r.content),header=True)
        w=WCS(h).celestial
        u,v=w.all_world2pix(ra,dec,0)
        x,y=np.rint([u,v]).astype(int)
        q.update(x=u-x,y=v-y,zp=h['MAGZERO'])
        a=f[y-38:y+39,x-38:x+39]
        assert a.shape==(77,77) and np.isfinite(a).mean()>.97 and np.allclose(w.pixel_scale_matrix*3600,np.diag([-.1,.1]),atol=.00015),(a.shape,w.pixel_scale_matrix)
        print(oid,t['observation_id_list'],q['zp'],flush=True)
        return q,a.astype('f')
    except Exception as e:
        q['err']=repr(e)[:180]
        print(oid,q['err'],flush=True)
        return q,None
if __name__=='__main__':
    jobs=[t for t in read('../../perimeter/priority/field/epochs/vis.csv') if t['processing_mode']=='WIDE']
    with ThreadPoolExecutor(3) as pool:ans=list(pool.map(one,jobs))
    save('visits.csv',[q for q,f in ans])
    np.savez_compressed('visits.npz',**{q['oid']:f for q,f in ans if f is not None})
