"""Re-read Q1 through Astropy's FITS binary table decoder and retain local rows."""
from verify_rows import *
def readback(t):
    r=requests.get(t['url'],timeout=120)
    r.raise_for_status()
    assert hashlib.sha256(r.content).hexdigest()==t['sha']
    out=[];n=0
    with fits.open(io.BytesIO(r.content),memmap=False) as f:
        for i in range(2,len(f),2):
            d=f[i].data
            n+=len(d)
            x,y=d['ALPHA_J2000'],d['DELTA_J2000']
            for j in np.flatnonzero(np.hypot((x-62.814926)*2394,(y+48.315190)*3600)<53):
                q={k:d[k][j].item() for k in ['NUMBER','ALPHA_J2000','DELTA_J2000','ALPHAWIN_J2000','DELTAWIN_J2000','FLAGS','SNR_WIN','MAG_AUTO']}
                out.append(dict(dither=t['name'].split('-')[3],hdu=i,**q))
    assert int(t['n'])==n
    print(t['name'],len(out),n,flush=True)
    return out
if __name__=='__main__':
    rows=[]
    for t in read('q1-scan.csv')[::-1]:
        rows+=readback(t)
        save('q1-field.csv',rows)
