import sys
sys.path[:0]=['..','../../../spt-ne']
from catalog import *
from scan import vacuum,predict
x0,y0=63.5537346,-46.2073575
def questions():
    for key,sql in [
        ('tables',"SELECT TOP 500 table_name FROM TAP_SCHEMA.tables WHERE table_name LIKE 'dr1.%'"),
        ('bands',"SELECT TOP 100 file_path,file_name,filter_name,instrument_name,zero_point,processing_mode FROM dr1.mosaic_product WHERE tile_index=101292159"),
        ('detectors',"SELECT TOP 100 DISTINCT product_type,filter_name,instrument_name FROM dr1.calibrated_frame WHERE observation_id IN ('3622','3623','3624')"),
        ('sir',"SELECT TOP 500 DISTINCT product_type FROM dr1.basic_download_data WHERE product_type LIKE '%Sir%'"),
        ('traces',"SELECT TOP 100 file_name,product_type,filter_name FROM dr1.calibrated_frame WHERE observation_id='3622' AND instrument_name='NISP'")]:
        yield key,sql
if __name__=='__main__':
    with ThreadPoolExecutor(3) as pool:save('inventory.csv',list(pool.map(getlist,questions())))
