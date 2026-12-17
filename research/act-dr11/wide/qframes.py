from catalog import *
def run():
    jobs=[('qmeta',"SELECT TOP 60 observation_id,file_name,file_path,creation_date,fov FROM q1.frame_catalog WHERE observation_id IN (3622,3623,3624,3626) AND instrument_name='VIS'"),('qtiles',"SELECT TOP 10 file_name,observation_id_list FROM q1.mosaic_product WHERE tile_index=102023479 AND instrument_name='VIS'")]
    save('qqueries.csv',list(map(getlist,jobs)))
if __name__=='__main__':run()
