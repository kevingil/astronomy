from retrieve_vis import *
qs=[('early',tap(eas,'SELECT TOP 150 observation_id,file_name,file_path,creation_date FROM q1.frame_catalog WHERE observation_id IN (3606,3607,3614,3615) AND instrument_name=\'VIS\'')),('qmeta',tap(eas,"SELECT TOP 150 column_name FROM TAP_SCHEMA.columns WHERE table_name='q1.frame_catalog'"))]
if __name__=='__main__':
    for j in qs:save(j[0]+'-response.csv',[fetch(j)])
