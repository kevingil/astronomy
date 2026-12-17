from details import *
def jobs2():
    for name in ['q1','dr1']:
        yield 'secondary-'+name,tap(eas,f'SELECT TOP 40 * FROM {name}.mer_segmentation_map WHERE tile_index=102021016')
        yield 'q1-morph' if name=='q1' else 'meta-bdd',tap(eas,f"SELECT TOP 10 * FROM q1.mer_morphology WHERE object_id={getids('q1')}" if name=='q1' else "SELECT TOP 300 column_name,description FROM TAP_SCHEMA.columns WHERE table_name='dr1.basic_download_data'")
    yield 'merq1-meta',tap(eas,"SELECT TOP 600 column_name FROM TAP_SCHEMA.columns WHERE table_name='q1.mer_catalogue'")
    yield 'merq1',tap(eas,f"SELECT TOP 80 * FROM q1.mer_catalogue WHERE object_id={getids('q1')}")
    yield 'irsa-seg',tap('https://irsa.ipac.caltech.edu/TAP/sync',"SELECT TOP 50 uri,contentlength FROM euclid.artifact_euclid_dr1 WHERE uri LIKE 'ibe/data/euclid/dr1/MER_SEG/101284308/%'")
    yield 'mer-lists',tap(eas,"SELECT TOP 50 * FROM dr1.mer_final_catalogue WHERE tile_index IN (101284308,102021016)")
    yield 'user-guide',tap(eas,"SELECT TOP 300 table_name,description FROM TAP_SCHEMA.tables WHERE table_name LIKE '%mer_morphology%'")
if __name__=='__main__':
    with ThreadPoolExecutor(2) as pool:save('related.csv',list(pool.map(fetch,jobs2())))
