"""Second pointing in the SPT-CLJ2040-fieldW archive group."""
import sys,json,hashlib
from pathlib import Path
sys.path.insert(0,'..')
from survey import *
from inventory import requests,make,np,WCS,io,fits
gs.a,gs.b=91.87979,-44.80555
dest=cache.parent/'spt-west-b'
dest.mkdir(exist_ok=True)
sys.path.append('../spt-west')
