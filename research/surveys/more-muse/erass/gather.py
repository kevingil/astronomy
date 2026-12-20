from pathlib import Path
import sys,hashlib,json
sys.path.insert(0,'..')
from survey import *
from inventory import requests,make,np,WCS,io,fits
gs.a,gs.b=75.3727105,-7.5520385
dest=cache.parent/'erass'
dest.mkdir(exist_ok=True)
import cubes
early=[0,1,2]
late=[3,4,5]
