from maps import *
def setup():
    for t in ['sir_science_frame','sir_frame_detectors','raw_frame','combined_spectra_product','aux_calibrated']:
        yield t,urlsql(t)
    yield 'types',"SELECT DISTINCT product_type FROM dr1.basic_download_data WHERE product_type LIKE '%Sir%'"
    yield 'observations',"SELECT DISTINCT product_type,filter_name,instrument_name FROM dr1.calibrated_frame WHERE observation_id IN ('3622','3623','3624')"
def urlsql(t):return 'SELECT TOP 1 * FROM dr1.'+t
if __name__=='__main__':
    with ThreadPoolExecutor(3) as pool:save('irschema.csv',list(pool.map(getlist,setup())))
