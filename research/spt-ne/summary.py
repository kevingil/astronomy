"""Print just repeated hypotheses, or all frozen hypotheses before replication."""
from retrieve import base,read,sys
from collections import Counter

rows=read(base/sys.argv[1])
print('by sign, outside 22 arcsec, repeated', Counter((r['sign'],float(r['radius'])>22,r.get('repeated')) for r in rows))
for t in rows:
    if t.get('repeated','1')=='1' and (len(sys.argv)<3 or float(t['sep'])>.8):
        print(*[t[k] for k in ['id','sign','i','j','radius','z','score','sep','survey','OII','Hb','weak','OIII','Ha','NII']],t.get('validation',''))
