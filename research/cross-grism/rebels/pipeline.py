from prep import *
def sample(t):
    raw,r=part(t,0,172800)
    f=io.BytesIO(raw)
    p=fits.Header.fromfile(f)
    h=fits.Header.fromfile(f)
    print(t['productFilename'],p.get('TITLE'),h['EXTNAME'],h['NAXIS1'],h['NAXIS2'],flush=True)
    print([h.get('TTYPE'+str(i+1)) for i in range(h['TFIELDS'])],flush=True)
    return r
jobs=[r for r in read('REBELS-25-products.csv') if '_t0' in r['productFilename'] and r['productFilename'].endswith('x1d.fits')]
if __name__=='__main__':
    with ThreadPoolExecutor(3) as p:store('pipeline.csv',list(p.map(sample,jobs)))
