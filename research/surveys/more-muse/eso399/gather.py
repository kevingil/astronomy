from pathlib import Path
import sys,hashlib,json
sys.path.insert(0,'..')
from survey import *
from inventory import requests,make,np,WCS,io,fits
gs.a,gs.b=301.740711,-34.549098
dest=cache.parent/'eso399'
dest.mkdir(exist_ok=True)
import cubes
narrow=[0,2,3,4,5]
wide=[1,6,7]
alpha,delta=gs.a,gs.b
cos=np.cos(np.deg2rad(delta))
def sky(x,y):return alpha-x/(3600*cos),delta+y/3600
def rel(a,b):return (alpha-a)*cos*3600,(b-delta)*3600
early=[1,8]
late=[6,7,9,10]
sys.path.extend(['../lrd2','../south'])
