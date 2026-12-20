"""Cache only row ranges crossing the expected first-order spectrum."""
from footprint import *
import struct,re
from pathlib import Path
def parameters():
    r=read('tails.csv')[0]
    raw=(dest/(r['name']+'-'+r['start']+'-'+r['n'])).read_bytes()
    assert hashlib.sha256(raw).hexdigest()==r['sha']
    blocks=[]
    for marker in re.finditer(b'\xd3BLK',raw):
        n=marker.start()
        size,flags,comp,alloc,used,data=struct.unpack('>HI4sQQQ',raw[n+4:n+38])
        assert not comp.strip(b'\x00') and used==data
        blocks.append(np.frombuffer(raw[n+6+size:n+6+size+used],dtype='<f8'))
    return blocks
coeff=parameters()
def solution(x,y,legacy=False):
    # ASDF order 1, using the direct position in detector pixels
    def surface(i):
        a=coeff[i].reshape((4,4))
        return np.polynomial.polynomial.polyval2d(x,y,a.T if legacy else a)
    xp=np.arange(2048)
    t=(xp-x-coeff[0][0])/coeff[0][1]
    yp=y+surface(2)+t*(surface(3)+t*surface(4))
    wave=surface(8)+t*(surface(9)+t*surface(10))
    return wave,yp
def part(t):
    raw,r=load(t)
    f=gs.io.BytesIO(raw)
    p=fits.Header.fromfile(f)
    h=fits.Header.fromfile(f)
    assert p['R_SPCWCS'].endswith('0236.asdf') if 'R_SPCWCS' in p else p['PUPIL']=='GRISMR'
    assert h['BITPIX']==-32 and h['NAXIS1']==2048 and h['EXTNAME']=='SCI'
    x,y=WCS(h).all_world2pix(ra,dec,0)
    # Keep the original byte ranges. The corrected coefficient order is used for analysis.
    _,yp=solution(x,y,legacy=True)
    wave,_=solution(x,y)
    lo=int(np.floor(np.min(yp)))-25
    hi=int(np.ceil(np.max(yp)))+26
    assert lo>0 and hi<2048
    science,record=load(t,f.tell()+lo*8192,(hi-lo)*8192)
    record.update(x=float(x),y=float(y),lo=lo,header=r['sha'],pa=p.get('PA_V3'),w0=wave[0],w1=wave[-1])
    print(r['name'],round(float(x),1),round(float(y),1),wave[0],wave[-1],flush=True)
    return record
if __name__=='__main__':
    jobs=sorted([r for r in read('grism.csv') if r['productFilename'].endswith('nrcalong_bsub.fits') and r['productFilename'].startswith(('jw01243001001_','jw01243001004_'))],key=lambda t:t['productFilename'])
    with gs.ThreadPoolExecutor(3) as pool:save('frames.csv',list(pool.map(part,jobs)))
