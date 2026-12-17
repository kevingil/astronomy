from retrieve_vis import *
def frames():
    sql="SELECT TOP 500 observation_id,instrument_name,filter_name,file_name,file_path,catalog_name,catalog_origin,catalog_type FROM dr1.frame_catalog WHERE observation_id IN ("+','.join(sorted(set(t for r in read('vis.csv') for t in r['observation_id_list'].split())))+")"
    yield 'catalogs',tap(eas,sql)
    a=','.join("'"+t['product_id'].split('compressed_')[0]+"compressed_mosaics-0'" for t in read('vis.csv'))
    yield 'files',tap(eas,"SELECT TOP 100 file_path,file_name_list,product_id,product_type FROM dr1.basic_download_data WHERE product_id IN ("+a+")")
    yield 'types',tap(eas,"SELECT DISTINCT product_type FROM dr1.basic_download_data WHERE product_type LIKE '%Mer%'")
    yield 'vframes',tap(eas,"SELECT TOP 2 * FROM dr1.frame_catalog WHERE instrument_name='VIS'")
def download(t):
    oid=t['mosaic_product_oid']
    url=make('https://eas.esac.esa.int/sas-cutout/cutout',TAPCLIENT='ASTROQUERY',FILEPATH=t['file_path']+'/'+t['file_name'],POS=f'CIRCLE,{ra:.8f},{dec:.8f},0.00092')
    row=dict(oid=oid,url=url,status='',sha='',x='',y='',shape='',pixels='',err='')
    try:
        r=requests.get(url,timeout=65)
        row.update(status=r.status_code,sha=hashlib.sha256(r.content).hexdigest())
        r.raise_for_status()
        d,h=fits.getdata(io.BytesIO(r.content),header=True)
        w=WCS(h).celestial
        xy=w.all_world2pix([[ra,dec],[62.80337538,-48.31696603]],0)
        row.update(x=xy[0,0],y=xy[0,1],shape=str(d.shape),pixels=hashlib.sha256(d.tobytes()).hexdigest())
        np.savez_compressed(oid+'.npz',d=d,h=h.tostring(),xy=xy)
        print(oid,d.shape,xy[0],np.nanmax(d),h.get('MAGZERO'),np.isfinite(d).mean(),flush=True)
    except Exception as e:row['err']=str(e)[:150];print(oid,row['err'],flush=True)
    return row
if __name__=='__main__':
    with ThreadPoolExecutor(3) as pool:
        save('frame-search.csv',list(pool.map(fetch,frames())))
        save('stamps.csv',list(pool.map(download,read('vis.csv')[::-1])))
