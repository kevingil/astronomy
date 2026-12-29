"""Compare initial offsets from both direct images for large-shift blocks."""
from gather import *
import align
if __name__=='__main__':
    rows=[]
    cubes.folder=dest/'diagnose'
    cubes.folder.mkdir(exist_ok=True)
    for p in dest.glob('*.fits.npz'):
        q=cubes.folder/p.name
        if not q.exists():q.symlink_to(p)
    align.dest=cubes.folder
    for j in [2,6]:
        r=cubes.piece((j,7050))
        for b in ['f070w','f090w']:
            for n in [12,32]:
                rows.append(dict(band=b,halfwidth=n,sha=r['science'],url=r['url'],**align.register(j,n,b)))
    save('registration.csv',rows)
