from footprint import *
def tail(t):
    n=168*1024
    raw,r=load(t,int(t['size'])-n,n)
    print(r['name'],raw.find(b'#ASDF'),flush=True)
    return r
if __name__=='__main__':
    jobs=[next(t for t in read('grism.csv') if t['productFilename'].endswith(s)) for s in ['nrcalong_bsub.fits','nrcalong_cal.fits']]
    save('tails.csv',[tail(t) for t in jobs])
