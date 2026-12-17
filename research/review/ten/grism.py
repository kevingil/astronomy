"""Diagnostic G141 signal at predicted wavelengths under the C III] interpretation."""
from xcheck import *
import tarfile

def load_inputs():
    fetch(('g141WD','https://raw.githubusercontent.com/gbrammer/grizli-config/master/WFC3.IR.G141.WD.V4.32.tar.gz',None))
    with tarfile.open(TEMP/'g141WD') as tar:
        (TEMP/'g141.conf').write_bytes(tar.extractfile('G141.F140W.V4.32.conf').read())
    for i in (1,2):
        for t in json.load(open(TEMP/f'wfcprod{i}'))['data']:
            if t['productFilename'].endswith('_flt.fits'):
                fetch((t['productFilename'],'https://mast.stsci.edu/api/v0.1/Download/file?uri='+t['dataURI'],None))

def measure():
    config={r.split()[0]:np.array(r.split()[1:],float) for r in (TEMP/'g141.conf').read_text().splitlines() if r.startswith(('DYDX_A_','DLDP_A_'))}
    rows=[]
    for i,line,visit in [(1,5100.23,54),(2,5274,51)]:
        paths=sorted(TEMP.glob(f'ibhm{visit}*flt.fits'))
        assert len(paths)==4
        for p in paths:
            with fits.open(p) as h:
                x,y=WCS(h[1].header,h).all_world2pix(*positions[keys[i]],1)
                a,b,c,d=[config[col]@np.array([1,x,y,x*x,x*y,y*y]) for col in ['DYDX_A_0','DYDX_A_1','DLDP_A_0','DLDP_A_1']]
                data=h['SCI'].data.copy()
                data[(h['DQ'].data & (4|16|32|256|512|1024|2048|4096|8192))!=0]=np.nan
                for label,rest in [('Hb',4862.68),('OIII4959',4960.30),('OIII5007',5008.24)]:
                    wl=rest*line*1.00028/1908.2
                    delta=(wl-c)/d/np.sqrt(1+b*b)
                    xp,yp=x+delta-1,y+a+b*delta-1
                    def aperture(shift):
                        x0,y0=round(float(xp)),round(float(yp+shift))
                        if not 7<x0<data.shape[1]-8:return np.nan
                        region=data[y0-2:y0+3,x0-7:x0+8].astype(float)
                        region-=np.nanmedian(region[[0,4]],axis=0)
                        core=region[1:4,6:9]
                        side=region[1:4,[0,1,2,12,13,14]]
                        if np.isfinite(core).sum()<7:return np.nan
                        return np.nanmean(core)-np.nanmedian(side)
                    ctrl=np.array([aperture(j) for j in range(-80,81,4) if abs(j)>=8])
                    mid=np.nanmedian(ctrl);scale=1.4826*np.nanmedian(abs(ctrl-mid))
                    score=lambda dy: round((aperture(dy)-mid)/scale,2)
                    rows.append(dict(name=keys[i],file=p.name,line=label,expected_A=round(wl,1),x=round(xp,2),y=round(yp,2),
                         contrast=score(0),minus2=score(-2),plus2=score(2),sha256=hashlib.sha256(p.read_bytes()).hexdigest()))
    write('g141',rows)
if __name__=='__main__':
    load_inputs()
    measure()
