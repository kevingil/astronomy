"""Extract source HDUs indexed by IRSA. Expects files sir13553 and sir4596."""
from astropy.io import fits
import csv
import numpy as np
from pathlib import Path
from astropy.coordinates import SkyCoord
import astropy.units as u
t=SkyCoord([62.8031858022,62.8033783361],[-48.3167906344,-48.3169642981],unit=u.deg)
obs=[]
for name,oid,src,ext in [('deep',13553,-628033555483169418,8560),('wide',4596,-628033537483169384,2066)]:
 with fits.open(f'sir{oid}',memmap=True) as hd:
  h=hd[ext-1].header
  assert h['OBJ_ID']==src and hd[ext].name.endswith('COMBINED1D_SIGNAL')
  data=hd[ext].data
  np.savetxt(name+'.csv',np.column_stack([data[k] for k in data.names]),delimiter=',',header=','.join(data.names),comments='',fmt='%.10g')
  sep=SkyCoord(h['RA_OBJ'],h['DEC_OBJ'],unit=u.deg).separation(t).arcsec
  obs.append(set(hd[0].header['OBSIDS'].split(',')))
  print(name,h['N_DITH'],sep)
assert not obs[0]&obs[1]
