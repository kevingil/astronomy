from prep import *
import re,struct
from scipy.ndimage import map_coordinates
def coefficients(r):
    p=cache/(r['name']+'-'+r['start']+'-'+r['n'])
    raw=p.read_bytes()
    assert hashlib.sha256(raw).hexdigest()==r['sha']
    data=[]
    for marker in re.finditer(b'\xd3BLK',raw):
        n=marker.start()
        h,flags,comp,alloc,used,size=struct.unpack('>HI4sQQQ',raw[n+4:n+38])
        assert not comp.strip(b'\x00') and used==size
        data.append(np.frombuffer(raw[n+6+h:n+6+h+used],dtype='<f8'))
    return data
def axis(t):return t['band']+t['module']+t['grism'][-1]
params={axis(t):coefficients(t) for t in read('A370-models.csv')}
def poly(arr,x,y):
    n=int(np.sqrt(len(arr)))
    return np.polynomial.polynomial.polyval2d(x,y,arr.reshape(n,n))
def displacement(x,y,l,key):
    arr=params[key]
    multi=key[1]=='3'
    axis=key[-1]
    n=8 if multi else 4
    a,b,c=[poly(t,x,y) for t in arr[n:n+3]]
    t=(l-a)/b
    for i in range(3):t-=(a+t*(b+t*c)-l)/(b+2*c*t)
    off,slope=arr[0 if axis=='R' else (6 if multi else 3)]
    along=off+slope*t
    j=0 if axis=='C' else (2 if multi else 1)
    p,q,r=[poly(u,x,y) for u in arr[j:j+3]]
    across=p+t*(q+t*r)
    return (along,across) if axis=='R' else (across,along)
