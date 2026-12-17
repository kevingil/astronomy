from deep import *
import math
def catalogue():
    out=[]
    for suf in ['deep_survey','wide_survey','deep_mode','wide_mode','q1']:
        for t in read(cache/('prior-C95-'+suf)):
            x=(62.819737-float(t['ra']))*3600*math.cos(math.radians(b))
            y=(float(t['dec'])+48.315922)*3600
            out.append(dict(release=suf,id=t['object_id'],ra=t['ra'],dec=t['dec'],west=x,north=y,sep=math.hypot(x,y),sep_nw=math.hypot(x-math.sqrt(2),y-math.sqrt(2)),vis=t['flux_vis_2fwhm_aper']))
    save('euclid.csv',out)
    return ','.join(sorted({q['id'] for q in out}))
def get(ids):
    for suf in ['deep','wide_survey']:
        for label,tab in [('line','euclid_dr1_spectro_line_features_spe_line_features_'),('candidate','euclid_dr1_spectro_z_spe_galaxy_candidates_')]:
            yield 'C95-list_'+label+suf,tap(api,f"SELECT TOP 500 * FROM {tab}{suf} WHERE object_id IN ({ids})")
    yield 'C95-list_files',tap(api,f"SELECT TOP 100 * FROM euclid.objectid_spectrafile_association_dr1 WHERE object_id IN ({ids})")
if __name__=='__main__':
    with ThreadPoolExecutor(2) as p:save('spectra-queries.csv',list(p.map(fetch,get(catalogue()))))
