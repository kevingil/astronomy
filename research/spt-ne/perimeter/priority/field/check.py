"""Verify the field evidence from local tables and ESA FITS cutouts."""
import os,hashlib,csv,math
from pathlib import Path
from statistics import median
root=Path(__file__).resolve().parent
def read(name):
    with (root/(name+'.csv')).open() as f:return list(csv.DictReader(f))
def verify():
    from astropy.io import fits
    from astropy.wcs import WCS
    import numpy as np
    for entry in (root/'gas.sha256').read_text().splitlines():
        sha,path=entry.split('  ')
        assert hashlib.sha256((root/path).read_bytes()).hexdigest()==sha
    maps=read('labels')
    assert len(maps)==13 and len(set(t['oid'] for t in maps))==13
    assert sum(int(t['matches']) for t in maps)==107 and sum(int(t['checked']) for t in maps)==108
    pos=[[62.803175838516054,-48.316786274425],[62.80337538,-48.31696603]]
    for t in maps:
        assert t['fg']==t['bg']==t['catalog'] and t['area']==t['pixels']
        path=root/('seg-'+t['oid']+'.fits')
        req=next(r for r in read('map-requests')+read('segment-tests') if r['oid']==t['oid'] and r['description']=='FITS')
        assert hashlib.sha256(path.read_bytes()).hexdigest()==req['sha']
        d,h=fits.getdata(path,header=True)
        u,v=np.rint(WCS(h).all_world2pix(pos,0)).astype(int).T
        assert (d[v,u]==int(t['catalog'])).all() and (d==int(t['catalog'])).sum()==int(t['area'])
    assert sum(int(t['n']) for t in read('lens-counts'))==2584
    assert 49.75<min(float(t['sep']) for t in read('lenses'))<49.76
    for t in read('cross'):
        assert t['n']==t['finite'] and t['id_hits']=='0'
        assert float(t['nearest'])>7 and float(t['nearest_bg'])>6
        assert math.isclose(float(t['nearest']),float(read(t['tag']+'-near')[0]['fg']))
    m=read('zoo-meta')[0]
    assert int(m['rows'])==380111 and 'md5:'+m['md5']==next(r['checksum'] for r in read('zen-15002907') if r['name']=='morphology_catalogue.csv')
    z=read('zoo-tile')
    assert len(z)==1778
    pair=next(t for t in z if t['object_id']==read('merq1')[0]['object_id'])
    assert pair['segmentation_map_id']=='102021016084992'
    assert .25<float(pair['merging_merger_fraction'])<.26 and .50<float(pair['merging_none_fraction'])<.51
    assert len(read('ratios'))==24 and len(read('excitation'))==64
    for t in read('ratios'):
        x,y=math.log10(float(t['NII'])/float(t['Ha'])),math.log10(float(t['OIII'])/float(t['Hb']))
        assert math.isclose(x,float(t['log_n2'])) and math.isclose(y,float(t['log_o3']))
        assert 1.3+.61/(x-.05)-y>.10 and 1.19+.61/(x-.47)-y>.21
    assert len(read('nitrogen'))==8 and all(float(t['fg'])<.13 and float(t['bg'])>.82 and t['flag']=='0' for t in read('nitrogen'))
    assert all(t['exceed']=='0' and int(t['n'])>=39 for t in read('excitation'))
    v=read('velocities')
    assert len(v)==64 and len(read('controls'))==2572
    for line in ['OIII','Ha']:
        for ap in ['0.6','0.8']:
            values=[float(t['velocity']) for t in v if t['ap']==ap and t['pa']=='76' and t['line']==line]
            assert len(values)==4 and min(values)<0<max(values)
    assert (root/'update.pdf').read_bytes().startswith(b'%PDF')
    print('Verified 13 shared segments, Euclid catalog matches, 24 line ratios, eight nitrogen centers and a failed velocity sign test.')
if __name__=='__main__':verify()
