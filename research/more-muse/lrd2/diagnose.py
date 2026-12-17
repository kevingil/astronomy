from gather import *
import align
if __name__=='__main__':
    cubes.folder=dest/'diagnose'
    cubes.folder.mkdir(exist_ok=True)
    cubes.piece((2,7050))
    for p in dest.glob('*.fits.npz'):
        q=cubes.folder/p.name
        if not q.exists():q.symlink_to(p)
    align.dest=cubes.folder
    for b in ['f070w','f090w']:
        for n in (12,32):
            print(b,n,align.register(2,n,b),flush=True)
