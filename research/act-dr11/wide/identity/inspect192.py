from survey import *
def tests():
    for k,s in [('files','SELECT TOP 1 * FROM dr1.files_table'),('aux','SELECT TOP 1 * FROM dr1.aux_common'),('bdd',"SELECT DISTINCT product_type FROM dr1.basic_download_data WHERE observation_id_list LIKE '%3622%'"),('spectype',"SELECT DISTINCT product_type_sas FROM dr1.aux_common"),('scic',"SELECT TOP 500 column_name FROM TAP_SCHEMA.columns WHERE table_name='dr1.spectro_line_features_spe_line_features_deep'")]:
        yield k,s
def probing():
    t=read('frames.csv')[3]
    u=dataurl(t)
    with requests.get(u,headers={'Range':'bytes=0-43199'},stream=True,timeout=65) as r:
        size=int(r.headers['Content-Range'].split('/')[-1])
        print('size',size,flush=True)
        a=r.content
    p,i=hdr(a);q,j=hdr(a,i)
    print(q['EXTNAME'],i,j,flush=True)
    off=j+2040*2040*4
    for _ in range(4):
        q,h=hdr(chunk(t,off,28800))
        print(off,q['EXTNAME'],h,q['BITPIX'],q['NAXIS1'],q['NAXIS2'],flush=True)
        off+=h+((q['NAXIS1']*q['NAXIS2']*abs(q['BITPIX'])//8+2879)//2880)*2880
if __name__=='__main__':
    with ThreadPoolExecutor(3) as pool:
        task=pool.submit(probing)
        save('metadata.csv',list(pool.map(getlist,tests())))
        task.result()
