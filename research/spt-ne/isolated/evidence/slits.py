from archive import *
def distance():
    out=[]
    for row in read('GS2012BQ059-15-table.csv'):
        c=SkyCoord(float(row['RA'])*15,float(row['DEC']),unit='deg')
        sep=c.separation(SkyCoord(ra,dec,unit='deg')).arcsec
        off,rad=[np.hypot(float(row['SLIT'+p+'_X']),float(row['SLIT'+p+'_Y'])) for p in ['POS','SIZE']]
        out.append(dict(id=row['ID'],sep=sep,slit_offset=off,half_diagonal=rad/2,lower=sep-off-rad/2-.64))
    return sorted(out,key=lambda t:t['lower'])
if __name__=='__main__':
    a=distance()
    save('coverage.csv',a)
    print(a[:2])
