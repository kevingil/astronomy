from archive import *
def fetch():
    sql="SELECT TOP 70 observation_id,observation_date_time_utc,duration,file_name,file_path,frame_seq FROM {}.calibrated_frame WHERE instrument_name='VIS' AND observation_id=3607"
    for release in ['q1','dr1']:
        yield release+'frames',tap('https://eas.esac.esa.int/tap-server/tap/sync',sql.format(release))
if __name__=='__main__':
    save('framequery.csv',list(map(pull,fetch())))
