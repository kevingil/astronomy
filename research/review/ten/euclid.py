from ancillary import *
def euclid():
    for mode in ['deep','wide']:
        for i in [0,1,2,5,6,9]:
            a,b=positions[keys[i]]
            q=f"""SELECT TOP 100 a.object_id,a.right_ascension AS ra,a.declination AS dec,l.spe_line_id,l.spe_line_central_wl_gf AS wave,l.spe_line_snr_gf AS snr,l.spe_line_flag AS flag FROM dr1.mer_catalogue_{mode}_survey AS a JOIN dr1.spectro_line_features_spe_line_features_{mode} AS l ON a.object_id=l.object_id WHERE 1=CONTAINS(POINT('ICRS',a.right_ascension,a.declination),CIRCLE('ICRS',{a},{b},0.001))"""
            yield 'eu'+mode+str(i),*tap('https://eas.esac.esa.int/tap-server/tap/sync',q)
    for i in [1,2,6]:
        a,b=positions[keys[i]]
        q=f"SELECT TOP 200 instrument,object,dp_type,dp_tech,release_date,ins_mode FROM dbo.raw WHERE ra BETWEEN {a-.012} AND {a+.012} AND dec BETWEEN {b-.012} AND {b+.012} AND dp_cat='SCIENCE' AND instrument='ERIS'"
        yield f'eris{i}',*tap('https://archive.eso.org/tap_obs/sync',q)
if __name__=='__main__':
    with ThreadPoolExecutor(3) as pool:list(pool.map(fetch,euclid()))
