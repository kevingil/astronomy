"""Optionally stage independent wavelength tiles with two workers."""
from gather import *
import runpy,tempfile
def go(k,group):
    worker=runpy.run_path('../lrd2/stream.py')
    for j in group:
        with tempfile.TemporaryDirectory(dir=dest) as tmp:
            cubes.folder=Path(tmp)
            worker['align'].dest=cubes.folder
            worker['process']((j,k))
if __name__=='__main__':
    from concurrent.futures import ProcessPoolExecutor
    assert Path('freeze.sha256').exists()
    with ProcessPoolExecutor(2) as pool:
        for k in [7050,6300,4800,5550]:
            list(pool.map(go,[k,k],[late[:2],late[2:]]))
    from stream import run
    run('late')
