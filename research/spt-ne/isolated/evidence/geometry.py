from singlevis import *
def size(g):
    return len(g.tostring())+((g['NAXIS1']*g['NAXIS2']*abs(g['BITPIX'])//8+2879)//2880)*2880
if __name__=='__main__':
    url=next(u for i,j,u in urls() if j=='00')
    offset=17280
    for m in range(5):
        g=head(get(url,offset,17280))
        print(m,offset,len(g.tostring()),g['EXTNAME'],g['BITPIX'],size(g),g.get('BUNIT'),g.get('MAGZERO'),flush=True)
        offset+=size(g)
