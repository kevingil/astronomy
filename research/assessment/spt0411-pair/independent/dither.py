from infrared import *
from astropy.io import fits
from collections import Counter
def individual():
 out=[]; ids={}
 for tag,oid,idx in [('deep',13553,8560),('wide',4596,2066)]:
  with fits.open('sir'+str(oid),memmap=True) as h:
   meta=h[idx-1].header
   prefix=meta['EXTNAME'].split('_')[0]+'_DITH1D_'
   z=idx+1
   ids[tag]=set()
   while h[z].name.startswith(prefix):
    hdu=h[z];z+=1
    if not hdu.name.endswith('_SIGNAL'):continue
    a=hdu.data
    d=[a[k].astype(float) for k in a.names]+[np.ones(len(a))]
    t=hdu.header
    ids[tag].add(t['PTGID'])
    for l,rest in LINES.items():
     w=1.32046*rest
     fixed=fit(d,w)
     v=(np.nan,)*4 if fixed is None else fixed
     out.append(dict(dataset=tag,pointing=t['PTGID'],disperser=t['GWA_POS'],tilt=t['GWA_TILT'],sigma=t['LSF_SIG'],line=l,amp=v[0],error=v[1],ratio=v[2],chi2=v[3]))
   assert len(ids[tag])==meta['N_DITH']
   print(tag,Counter((r['disperser'],r['tilt']) for r in out if r['dataset']==tag and r['line']=='Pa_delta'))
 assert not ids['wide']&ids['deep']
 write('dithers.csv',out)
if __name__=='__main__':
 individual()
 d=list(csv.DictReader(open('dithers.csv')))
 for s in ['deep','wide']:
  for l in ['SIIIb','Pa_delta','HeI','Pa_gamma','Pa_beta']:
   a=[r for r in d if r['dataset']==s and r['line']==l and r['ratio']!='nan']
   print(s,l,len(a),sum(float(r['amp'])>0 for r in a),[round(float(r['ratio']),2) for r in a] if s=='wide' else '')
