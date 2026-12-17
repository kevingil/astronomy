from selectpeaks import *
from testlines import process,find,validate
def manifest():
    files=['protocol.md','products.py','selectpeaks.py','run.py','../positions.py','../project.py','../testlines.py','../../spt-ne/retrieve.py','../../ab/muse/ne-offsets.csv','../../ab/muse/core-offsets.csv','maps.csv']
    files+=[key+'-'+suffix for key in fields for suffix in ['map.npz','mer.csv','positions.csv','early.csv','trials.csv']]
    return ''.join(hashlib.sha256(Path(s).read_bytes()).hexdigest()+'  '+s+'\n' for s in files)
if __name__=='__main__':
    lock=Path('freeze.sha256')
    mode=sys.argv[1]
    if mode=='early':
        assert not lock.exists()
        for key in fields:
            select(key)
            find(key,process(key,[0,1],'early'))
        lock.write_text(manifest())
    elif mode=='late':
        assert lock.read_text()==manifest()
        for key in fields:validate(key,process(key,[2,3],'late'))
    else:raise ValueError(mode)
