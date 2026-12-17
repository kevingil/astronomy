from nearest import *
sites=read('early.csv')
def grab(f,w,t,i):
    a=sites[i]
    x,y=w.all_world2pix(float(a['ra']),float(a['dec']),0)
    u,v=np.rint([x,y]).astype(int)
    img=f[v-25:v+26,u-25:u+26]
    assert img.shape==(51,51) and np.isfinite(img).all()
    t.update({f'x{i}':x-u,f'y{i}':y-v})
    return img.astype('f')
def loadimage(t):
    tag=t['mosaic_product_oid']
    path=url('https://eas.esac.esa.int/sas-cutout/cutout',TAPCLIENT='ASTROQUERY',FILEPATH=t['file_path']+'/'+t['file_name'],POS='CIRCLE,63.5507,-46.2080,0.0033')
    row=dict(oid=tag,obs=t['observation_id_list'],url=path,sha='',zp='',error='',x0='',y0='',x4='',y4='',x17='',y17='')
    try:
        r=requests.get(path,timeout=65)
        r.raise_for_status()
        f,h=fits.getdata(io.BytesIO(r.content),header=True)
        w=WCS(h).celestial
        assert np.allclose(w.pixel_scale_matrix*3600,np.diag([-.1,.1]),atol=1.e-5)
        row.update(sha=hashlib.sha256(r.content).hexdigest(),zp=h['MAGZERO'])
        d={tag+'-'+str(i):grab(f,w,row,i) for i in [0,4,17]}
    except Exception as e:
        row.update(error=repr(e)[:120])
        d={}
    print(tag,row['error'],flush=True)
    return row,d
if __name__=='__main__':
    with ThreadPoolExecutor(3) as pool:results=list(pool.map(loadimage,read('visits.csv')))
    save('stacks.csv',[t for t,d in results])
    np.savez_compressed('optical.npz',**{k:q for t,d in results for k,q in d.items()})
