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
params={t['module']+t['grism'][-1]:coefficients(t) for t in read('HUDF-WFSS-Center-models.csv')}
def poly(arr,x,y):
    n=int(np.sqrt(len(arr)))
    return np.polynomial.polynomial.polyval2d(x,y,arr.reshape(n,n))
def displacement(x,y,l,axis):
    arr=params[axis];axis=axis[-1]
    a,b,c=[poly(t,x,y) for t in arr[8:11]]
    d=0.
    t=(l-a)/b
    for i in range(3):
        t-=(a+t*(b+t*(c+t*d))-l)/(b+t*(2*c+3*d*t))
    off,slope=arr[0 if axis=='R' else 6]
    along=off+slope*t
    p,q,r=[poly(u,x,y) for u in (arr[2:5] if axis=="R" else arr[:3])]
    across=p+t*(q+t*r)
    return (along,across) if axis=='R' else (across,along)
if __name__=='__main__':
    for axis,a in params.items():
        print(axis,[len(u) for u in a[:8]])
        print([v[:2] for v in a[:8]])
        for l in [2.55,2.8,3.10]:print(l,displacement(1024.,1024.,l,axis))
