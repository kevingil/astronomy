from base226 import *
import requests,io,urllib.parse
epochs=Path('../perimeter/priority/field/epochs')
def acquire(row):
    oid=row['mosaic_product_oid']
    url='https://eas.esac.esa.int/sas-cutout/cutout?'+urllib.parse.urlencode(dict(TAPCLIENT='ASTROQUERY',FILEPATH=row['file_path']+'/'+row['file_name'],POS=f'CIRCLE,{ra:.8f},{dec:.8f},0.0013'))
    t=dict(oid=oid,obs=row['observation_id_list'],url=url,status='',sha='',dx='',dy='',zp='',err='')
    try:
        r=requests.get(url,timeout=65)
        t.update(status=r.status_code,sha=hashlib.sha256(r.content).hexdigest())
        r.raise_for_status()
        f,h=fits.getdata(io.BytesIO(r.content),header=True)
        a=stamp(f,h,t)
        print(oid,flush=True)
        return t,a
    except Exception as e:
        t['err']=repr(e)[:120]
        print(oid,t['err'],flush=True)
        return t,None
def stamp(f,h,t):
    w=WCS(h).celestial
    u,v=w.all_world2pix(ra,dec,0)
    x,y=np.rint([u,v]).astype(int)
    t.update(dx=u-x,dy=v-y,zp=h['MAGZERO'])
    a=f[y-40:y+41,x-40:x+41]
    assert a.shape==(81,81) and np.isfinite(a).all() and np.allclose(w.pixel_scale_matrix*3600,np.diag([-.1,.1]),atol=.00015)
    return a.astype('f')
if __name__=='__main__':
    jobs=[t for t in read(epochs/'vis.csv') if t['processing_mode']=='WIDE']
    with ThreadPoolExecutor(3) as pool:data=list(pool.map(acquire,jobs))
    for k in ('VIS','Q1'):
        raw=(cache/(k+'.fits')).read_bytes()
        t=dict(oid=k,obs='',url=k+'.fits',status='local',sha=hashlib.sha256(raw).hexdigest())
        a=stamp(*fits.getdata(io.BytesIO(raw),header=True),t)
        data.append((t,a))
    save('visits.csv',[t for t,z in data])
    np.savez_compressed('visits.npz',**{t['oid']:z for t,z in data if z is not None})
