"""Compare Q1 morphology scores on the same tile and size range."""
from archives import *
def project(rows):
    fields=['object_id','right_ascension','declination','segmentation_area','segmentation_map_id','tile_index','mag_segmentation','merging_none_fraction','merging_minor-disturbance_fraction','merging_major-disturbance_fraction','merging_merger_fraction']
    return [{k:t[k] for k in fields} for t in rows]
def compare():
    data=read('zoo-tile.csv')
    ident=read('merq1.csv')[0]['object_id']
    target=next(r for r in data if r['object_id']==ident)
    for t in data:t['sep']=sep(t['right_ascension'],t['declination'])
    save('zoo-near.csv',sorted(data,key=lambda t:t['sep'])[:8])
    value=float(target['merging_merger_fraction'])
    print(value,target['sep'])
    results=[]
    for name,sel in [('tile',lambda t:True),('area',lambda t:700<float(t['segmentation_area'])<1200),('area_mag',lambda t:700<float(t['segmentation_area'])<1200 and abs(float(t['mag_segmentation'])-float(target['mag_segmentation']))<.5)]:
        chosen=[t for t in data if t['object_id']!=ident and sel(t)]
        vals=[float(t['merging_merger_fraction']) for t in chosen if t['merging_merger_fraction'] and math.isfinite(float(t['merging_merger_fraction']))]
        results.append(dict(selection=name,n=len(chosen),usable=len(vals),equal_or_higher=sum(v>=value for v in vals)))
    print(results)
    save('zoo-controls.csv',results)
if __name__=='__main__':
    data=project(read('zoo-tile.csv'))
    assert len(data)==1778
    save('zoo-tile.csv',data)
    compare()
