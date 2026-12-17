"""Use LRD-2 algorithms while resolving local preparation and exposure groups first."""
import sys,runpy
from pathlib import Path
name=sys.argv.pop(1)
from prepare import gs
if name!='camera':import gather
sys.path.insert(0,'../lrd2')
if name=='camera':
    p=Path('../lrd2/camera.py')
else:
    p=Path('../lrd2')/(name+'.py')
runpy.run_path(str(p),run_name='__main__')
