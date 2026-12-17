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
params={t['grism'][-1]:coefficients(t) for t in read('REBELS-25-models.csv') if t['module']=='A'}
def poly(arr,x,y):
    n=int(np.sqrt(len(arr)))
    return np.polynomial.polynomial.polyval2d(x,y,arr.reshape(n,n))
def displacement(x,y,l,axis):
    arr=params[axis]
    a,b,c=[poly(t,x,y) for t in arr[4:7]]
    d=0.
    t=(l-a)/b
    for i in range(3):
        t-=(a+t*(b+t*(c+t*d))-l)/(b+t*(2*c+3*d*t))
    off,slope=arr[0 if axis=='R' else 3]
    along=off+slope*t
    p,q,r=[poly(u,x,y) for u in (arr[1:4] if axis=='R' else arr[:3])]
    across=p+t*(q+t*r)
    return (along,across) if axis=='R' else (across,along)
if __name__=='__main__':
    for axis,a in params.items():
        print(axis,[len(u) for u in a[:8]])
        print([v[:2] for v in a[:8]])
        for l in [3.91,4.4,4.96]:print(l,displacement(1024.,1024.,l,axis))
