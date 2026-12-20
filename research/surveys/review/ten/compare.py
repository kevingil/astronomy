"""Compare re-fetched original cutouts with the new cutouts at common wavelengths."""
from lines import *

def compare():
    rows=[]
    for row in read(ROOT/'lines/5100/inputs.csv')+read(ROOT/'lines/nancy/Nancy-inputs.csv'):
        if not row['sha256']:continue
        obs=row['obs']
        small=TEMP/obs
        original=TEMP/('exact'+obs)
        anchor=5100 if obs.startswith('401') else (4863 if obs=='4958584' else 8226)
        with fits.open(small) as f,fits.open(original) as g:
            a,b=f[1].data,g[1].data
            w,v=WCS(f[1].header),WCS(g[1].header)
            wl=w.spectral.pixel_to_world_values(np.arange(len(a)))*1e10
            z=np.flatnonzero(abs(wl-anchor)<30)
            x,y,k=np.rint(v.world_to_pixel_values(*w.pixel_to_world_values(0,0,z[0]))).astype(int)
            b=b[k:k+len(z),y:y+a.shape[1],x:x+a.shape[2]]
            same=np.array_equal(a[z],b,equal_nan=True)
            rows.append(dict(obs=obs,anchor=anchor,planes=len(z),x=x,y=y,identical_pixels=same,
                match_old_hash=hashlib.sha256(original.read_bytes()).hexdigest()==row['sha256'],
                new_sha=hashlib.sha256(original.read_bytes()).hexdigest()))
    write('cutouts',rows)
if __name__=='__main__':compare()
