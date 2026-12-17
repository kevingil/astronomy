"""DES J0603-3558 repeated MUSE spectra."""
import sys,json,hashlib
from pathlib import Path
sys.path.insert(0,'..')
from survey import *
from inventory import requests,make,np,WCS,io,fits
gs.a,gs.b=90.987398,-35.969564
dest=cache.parent/'des0603'
dest.mkdir(exist_ok=True)
sys.path.append('../spt-west')
