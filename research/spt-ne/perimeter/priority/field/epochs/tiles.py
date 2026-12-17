from retrieve_vis import *
def jobs2():
    yield 'vis',tap(eas,"SELECT TOP 100 file_name,file_path,observation_id_list,mosaic_product_oid,zero_point,processing_mode,filter_name,tile_index,checksum,product_id FROM dr1.mosaic_product WHERE instrument_name='VIS' AND tile_index IN (102021016,101284308)")
    yield 'cutmeta',tap(eas,"SELECT column_name FROM TAP_SCHEMA.columns WHERE table_name='dr1.mer_cutouts_deep_visits'")
    yield 'cal',tap(eas,"SELECT TOP 2 * FROM dr1.calibrated_frame")
    yield 'frames',tap(eas,"SELECT TOP 2 * FROM dr1.frame_catalog")
if __name__=='__main__':
    with ThreadPoolExecutor(3) as pool:save('tiles.csv',list(pool.map(fetch,jobs2())))
